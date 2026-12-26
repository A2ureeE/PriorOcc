"""Frozen v10.1 assignment, measured at GT first-hit depth on fold 5 dev.

Predict every displacement before reading labels. The hit is the unit of
scoring, not a unique voxel. This tests placement conditional on depth,
not the accuracy of a depth predictor or end-to-end occupancy mIoU.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b

VARIANT = 'Real_v101_assign'
METHODS = ('center', 'forward', 'reverse', 'mean')


def offsets(ownership, dp):
    """Expected offset in units of 4 pixels, TL BL TR BR. No GT required."""
    tl, bl, tr, br = ownership.float().softmax(1).unbind(1)
    shift = torch.stack(((tr+br)-(tl+bl), (bl+br)-(tl+tr)), -1)
    mean = (shift*dp.float().unsqueeze(-1)).sum(1)
    retained = dp > (1./dp.size(1))
    retained.scatter_(1, dp.argmax(1, keepdim=True), True)
    return shift, mean, retained


def predict(model, features):
    top, fine, coarse = features
    x = model.depth_conv(top.float())
    dp = model.lifter.forward_marginal(x[:, :b.D_BINS], x[:, b.D_BINS:])[0]
    _, ownership = model.subcell(fine, coarse)
    return offsets(ownership, dp)


def voxel(xyz, grid, shape):
    """Flat XYZ index. All out-of-volume locations count as misses."""
    index = 0
    inside = torch.ones(xyz.shape[:-1], dtype=torch.bool)
    for axis, x, size in zip('xyz', xyz.unbind(-1), shape):
        start, _, step = grid[axis]
        i = ((x-start)/step).floor().long()
        inside &= (i >= 0) & (i < size)
        index = index*size + i.clamp(0, size-1)
    return index.masked_fill(~inside, -1)


def targets(points, labels, visible, grid):
    depth, category = b.surface.quadrant_hits(points, labels, visible, grid)
    quad, pixel = (category >= 0).nonzero(as_tuple=True)
    d = depth[quad, pixel]
    cls = category[quad, pixel]
    h, w = points.shape[2:4]
    view = pixel // (h*w)
    row, col = (pixel // w) % h, pixel % w
    at = (view, d, row, col)
    center = points[at]
    # Use the same differences and floating-point order as quadrant_hits.
    corner = points[view, d, 0, 0]
    dx = (points[view, d, 0, 1]-corner)*.25
    dy = (points[view, d, 1, 0]-corner)*.25
    delta = torch.where((quad >= 2)[:, None], dx, -dx) + torch.where(
        (quad % 2 == 1)[:, None], dy, -dy)
    exact = voxel(center+delta, grid, labels.shape)
    if not ((exact >= 0) & visible.flatten()[exact] & (labels.flatten()[exact] == cls)).all():
        raise ValueError('First-hit coordinate or quadrant order mismatch')
    other = (category[:, pixel] >= 0) & (category[:, pixel] != cls)
    mixed = other.any(0)
    paired = (other & (depth[:, pixel] != d)).any(0)
    return at, center, dx, dy, exact, cls, mixed, paired


def counts(prediction, target, labels, visible, grid):
    shift, mean, retained = prediction
    at, center, dx, dy, exact, cls, mixed, paired = target
    view, _, row, col = at
    delta = shift[at]
    avg = mean[view, row, col]
    uv = torch.stack((torch.zeros_like(delta), delta, -delta, avg))
    xyz = center + (dx * uv[..., :1] + dy * uv[..., 1:])
    index = voxel(xyz, grid, labels.shape)
    good = (index >= 0) & visible.flatten()[index]
    hit = good & (labels.flatten()[index] == cls)
    match = index == exact
    if (match & ~hit).any():
        raise ValueError('An exact match must recover the visible class')
    stats = torch.stack((torch.ones_like(hit), good, hit, match), -1)
    all_hits = torch.ones_like(cls, dtype=torch.bool)
    for kind, rays in (('all', all_hits), ('mixed', mixed), ('paired', paired)):
        for selection, keep in (('all', all_hits), ('retained', retained[at])):
            for category, mask in (('all', all_hits), ('car', cls == 4), ('pedestrian', cls == 7)):
                yield (kind, selection, category), stats[:, rays & keep & mask].sum(1).numpy()


def load(pack, seed):
    path = Path('work_dirs/v101_geometry') / f'{VARIANT}_{seed}.pth'
    b.verify_fold(path, 5)
    net = b.RealV7BenchModel(VARIANT, pack['depth_w'], pack['depth_b']).eval()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net


@torch.inference_mode()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v101_rgb.json', mmap=True)
    if set(pack) & {'segs', 'layout', 'subcell_labels'}:
        raise ValueError('Use only the deployment RGB cache')
    _, ids = b.scene_split(pack['scenes'], 5)
    if len(ids) != 162 or {pack['scenes'][i] for i in ids} != set(b.FULL_VAL_MINI):
        raise ValueError('Unexpected development split')
    models = [load(pack, s) for s in (0, 1)]
    totals = defaultdict(lambda: np.zeros((4, 4), np.int64))
    for j, i in enumerate(ids):
        scene = pack['scenes'][i]
        if not j or pack['scenes'][ids[j-1]] != scene:
            print('frame', j, scene, flush=True)
        features = b.frame_features(pack, i, 'cpu', VARIANT)
        predictions = [predict(net, features) for net in models]
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(pack['gt_paths'][i], allow_pickle=False) as gt:
            labels = torch.from_numpy(gt['semantics'])
            visible = torch.from_numpy(gt['mask_camera'].astype(bool))
        target = targets(points, labels, visible, b.GRID_CFG)
        for seed, prediction in enumerate(predictions):
            for group, row in counts(prediction, target, labels, visible, b.GRID_CFG):
                for scope in (scene, 'all'):
                    totals[(seed, scope, *group)] += row
    with out.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed', 'scene', 'group', 'bins', 'category', 'method', 'hits',
                         'visible', 'same_class', 'same_xyz', 'same_class_pct', 'same_xyz_pct'])
        for key, matrix in sorted(totals.items()):
            for method, (n, seen, hit, match) in zip(METHODS, matrix):
                writer.writerow([*key, method, n, seen, hit, match,
                                 100*hit/n if n else '', 100*match/n if n else ''])
    print('Wrote', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v104_predicted_landing.csv'))
    run(parser.parse_args().out)
