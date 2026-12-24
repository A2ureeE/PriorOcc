"""Sensitivity check on printed examples only. No benchmark or model inference."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def read(path):
    # Ma et al., I2F Fig. 6, arXiv:2301.01149 p.10 at 144 dpi. Same inset for all panels.
    page = np.array(Image.open(path).convert('RGB'))
    if page.shape != (1584, 1224, 3):
        raise ValueError('Expected page 10 at 144 dpi')

    def extract(x):
        top = (97, 222, 344, 465, 585, 707, 829, 950)
        panels = np.stack([page[y:y+112, x:x+224] for y in top])
        return torch.from_numpy(panels).permute(0, 3, 1, 2).float()

    def decode(x):
        z = extract(x)
        def near(color):
            return (z-z.new_tensor(color)[None, :, None, None]).square().sum(1, True).sqrt()
        return near([128, 64, 128]), near([244, 35, 232])

    return extract(130)/255, {tag: decode(x) for tag, x in [('CAG', 372), ('I2F', 616), ('GT', 862)]}


def resize(x, shape):
    return F.interpolate(x, size=shape, mode='bilinear', align_corners=False)


def guided(q, rgb, window=5):
    """Estimate local slopes from the covariance of coarse colors and scores."""
    base = q[:, 1:2]-q[:, :1]
    size = rgb.shape[-2:]
    x = F.adaptive_avg_pool2d(rgb, base.shape[-2:])
    w = q.sum(1, keepdim=True).square()
    inputs = torch.cat([w*x, w*base, w*x*base, w*x.square(), w], 1)
    sums = F.avg_pool2d(inputs, window, 1, window//2, count_include_pad=False)
    mx, my, xy, xx, _ = (sums/sums[:, -1:].clamp_min(1.e-6)).split([3, 1, 3, 3, 1], 1)
    beta = (xy-mx*my)/((xx-mx.square()).sum(1, True).clamp_min(0)+.0025)
    return resize(base, size)+(resize(beta, size)*(rgb-resize(x, size))).sum(1, keepdim=True)


def candidates(rgb, pred, scale):
    size = pred.shape[-2:]
    q = F.avg_pool2d(pred, scale)
    z = pred[:, 1:]-pred[:, :1]
    yield 'fine', z
    yield 'coarse', resize(q[:, 1:]-q[:, :1], size)
    for name, (h, w) in dict(vertical=(4, 1), horizontal=(1, 4), square=(2, 2)).items():
        sub = F.avg_pool2d(z, (scale//h, scale//w))
        yield name, resize(sub, size)
        if name == 'vertical':
            n, _, ih, iw = sub.shape
            flipped = sub.reshape(n, 1, ih//4, 4, iw).flip(3).reshape_as(sub)
            yield 'reverse', resize(flipped, size)
    yield 'guided', guided(q, rgb)
    yield 'misaligned', guided(q, rgb.roll(1, 0))


def run(page, output):
    rgb, masks = read(page)
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['source', 'radius', 'scale', 'mode', 'dx', 'dy', 'scene', 'road_pixels',
                         'walk_pixels', 'road_to_walk', 'walk_to_road', 'road_tie', 'walk_tie',
                         'walk_lost', 'walk_recovered'])
        for radius in [48, 36, 60]:
            gt = torch.cat([a < radius for a in masks['GT']], 1)
            for src in ('CAG', 'I2F'):
                pair = torch.cat([a < radius for a in masks[src]], 1).float()
                ok = pair.sum(1, True) > 0
                for scale in [8, 4]:
                    variants = dict(candidates(rgb, pair, scale))
                    offsets = [(0, 0)]
                    if radius == 48 and scale == 8:
                        offsets += [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    for dx, dy in offsets:
                        # Shift only the reference, with zero padding, never wrap across the edge.
                        moved = F.pad(gt, (1, 1, 1, 1))[..., 1+dy:113+dy, 1+dx:225+dx]
                        r, w = (z & ok for z in moved.split(1, 1))
                        for mode, x in variants.items():
                            former = variants['fine']
                            cols = [r, w, r & (x > 0), w & (x < 0), r & (x == 0), w & (x == 0),
                                    w & (former > 0) & (x < 0), w & (former < 0) & (x > 0)]
                            counts = torch.stack([c.flatten(1).sum(1) for c in cols], 1)
                            for i, row in enumerate(counts):
                                writer.writerow([src, radius, scale, mode, dx, dy, i+1, *row.tolist()])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('page', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.page, args.output)
