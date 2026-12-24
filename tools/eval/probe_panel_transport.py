"""Subcell information in previously published street-scene panels, not a benchmark."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

# Seven common categories plus a catch-all score. Other includes rejected prediction colors.
COLORS = [[128, 64, 128], [244, 35, 232], [0, 0, 142], [220, 20, 60], [70, 70, 70], [107, 142, 35], [70, 130, 180],
          [102, 102, 156], [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0], [152, 251, 152],
          [255, 0, 0], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32], [0, 0, 0], [255, 255, 255]]


def panels(file, name):
    page = torch.from_numpy(np.array(Image.open(file).convert('RGB'))).permute(2, 0, 1).float()
    if page.shape != (3, 1584, 1224):
        raise ValueError('Expected a 144 dpi page')
    if name == 'i2f':
        return [torch.stack([page[:, y:y+112, x:x+224] for y in (97, 222, 344, 465, 585, 707, 829, 950)])
                for x in (130, 616, 862)]
    if name == 'fcn':
        return [torch.stack([page[:, y+2:y+90, x+4:x+180] for y in (112, 209, 307, 405)])
                for x in (115, 722, 924)]
    if name == 'drn':
        return [torch.stack([page[:, y+2:y+98, x+5:x+197] for x in (228, 431, 634, 837)])
                for y in (144, 551, 246)]
    if name == 'ada':
        return [torch.stack([page[:, y+5:y+133, x+6:x+150] for y in (660, 812, 964)])
                for x in (108, 959, 278)]
    if name == 'dma':
        return [torch.stack([page[:, y+5:y+133, x+4:x+268] for y in (970, 1108, 1246)])
                for x in (202, 751, 476)]
    raise ValueError(name)


def classes(pic, radius=48):
    distances=(pic[:,None]-pic.new_tensor(COLORS)[None,:,:,None,None]).square().sum(2)
    d, label = distances.min(1)
    return torch.where(d < radius**2, label, 255)


def encode(pic, radius=48):
    label = classes(pic, radius)
    return F.one_hot(label.clamp_max(7), 8).permute(0, 3, 1, 2).float()


def refine(q, rgb, factor=4, color=False, balance=True):
    """Redistribute a patch histogram according to surrounding semantic gradients."""
    def repeat(x):
        return F.interpolate(x, scale_factor=factor, mode='nearest')

    def avg(x):
        return F.avg_pool2d(x, factor)

    local = F.interpolate(q, scale_factor=factor, mode='bilinear', align_corners=False)
    scores = 8*(local-repeat(q))
    if color:
        # Optional local RGB regression. Each neighbour supplies one estimate
        # of the direction and sign of change in every semantic channel.
        fine = F.adaptive_avg_pool2d(rgb, local.shape[-2:])
        coarse = avg(fine)

        def neighbours(x):
            return F.unfold(x, 3, padding=1).reshape(len(x), x.size(1), 9, *q.shape[-2:])

        def expand(x):
            return repeat(x.flatten(1, 2)).unflatten(1, (x.size(1), 9))

        vec = expand(neighbours(coarse)-coarse[:, :, None])
        valid = repeat(neighbours(torch.ones_like(q[:, :1]))[:, 0])
        diff = fine-repeat(coarse)
        dot = (vec*diff[:, :, None]).sum(1)/(.0005+vec.square().sum(1))
        weights = dot.clamp(-1, 1)*valid
        scores += 8*(expand(neighbours(q)-q[:, :, None])*weights[:, None]).mean(2)
    z = repeat(q)*scores.clamp(-10, 10).exp()
    z = z/z.sum(1, True).clamp_min(1e-8)
    if not balance:
        return z
    for _ in range(3):
        z = z*repeat(q/avg(z).clamp_min(1e-8))
        z = z/z.sum(1, True).clamp_min(1e-8)
    # Round to the specified histogram. Remove excess proportionally and
    # distribute freed space to the classes still missing probability.
    z = z*repeat((q/avg(z).clamp_min(1e-8)).clamp_max(1.))
    deficit = (q-avg(z)).clamp_min(0)
    fill = deficit/deficit.sum(1, True).clamp_min(1e-8)
    return z+(1-z.sum(1, True)).clamp_min(0)*repeat(fill)


def histogram(results, target):
    known = target < 19
    k = target[known].clamp_max(7)*8 + results[known]
    return torch.bincount(k, minlength=64).reshape(8, 8)


def cases(rgb, pred, stride):
    q = F.avg_pool2d(pred, stride)
    balanced = refine(q, rgb)
    n, c, h, w = q.shape
    yield 'original', pred
    yield 'bilinear', q
    yield 'free', refine(q, rgb, balance=False)
    yield 'balanced', balanced
    yield 'reversed', balanced.reshape(n, c, h, 4, w, 4).flip((3, 5)).reshape_as(balanced)
    yield 'rgb', refine(q, rgb, color=True)
    yield 'unrelated_rgb', refine(q, rgb.roll(1, 0), color=True)
    yield 'rows_observed', F.avg_pool2d(pred, (stride//4, stride))
    yield 'columns_observed', F.avg_pool2d(pred, (stride, stride//4))
    yield 'square_observed', F.avg_pool2d(pred, stride//2)


def run(folder, output):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['panel', 'radius', 'stride', 'mode', 'scene',
                         *[f'true{i}_pred{j}' for i in range(8) for j in range(8)]])
        for name in ('i2f', 'fcn', 'drn', 'ada', 'dma'):
            rgb, prediction, truth = panels(folder/(name+'.jpg'), name)
            for radius, stride in ((48, 8), (36, 8), (60, 8), (48, 4)):
                gt = classes(truth, radius)
                for mode, z in cases(rgb/255, encode(prediction, radius), stride):
                    result = F.interpolate(z, size=gt.shape[-2:], mode='bilinear',
                                           align_corners=False).argmax(1)
                    counts = torch.stack([histogram(y, t) for y, t in zip(result, gt)])
                    for i, h in enumerate(counts):
                        writer.writerow([name, radius, stride, mode, i+1, *h.flatten().tolist()])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('output', type=Path)
    torch.set_num_threads(1)
    args = ap.parse_args()
    run(args.folder, args.output)
