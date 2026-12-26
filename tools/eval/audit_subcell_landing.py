"""GT oracle for subcell landing, never an inference path or mIoU measurement.

At each (camera, coarse pixel, first-hit depth) evaluate one proposed location
against every visible quadrant that hit that depth. The primary averages count
individual hits. group_* first averages within each selected group. Every
candidate sees identical denominators, including outside-grid and hidden misses.
Ranges use the horizontal ego distance of the original central sample.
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
from tools.eval.forecast_priorocc_mini import DYNAMIC


METHODS = ('center', 'visible_mean', 'depth_mean', 'reverse_mean', 'best_quadrant')


def lookup(xyz, labels, visible, grid):
    """Flat XYZ cell id (-1 outside), camera-visible GT label (-1 unavailable)."""
    valid = torch.ones(xyz.shape[:-1], dtype=torch.bool)
    cell = 0
    for i, (key, n) in enumerate(zip('xyz', labels.shape)):
        start, _, step = grid[key]
        ix = ((xyz[..., i] - start) / step).floor().long()
        valid &= (ix >= 0) & (ix < n)
        cell = n * cell + ix.clamp(0, n - 1)
    cls = labels.flatten()[cell].long()
    return cell.masked_fill(~valid, -1), cls.masked_fill(~(valid & visible.flatten()[cell]), -1)


def landing(points, labels, visible, grid):
    """Group by camera/pixel and depth only, without splitting by class."""
    _, bins, h, w = points.shape[:4]
    depth, cls = b.surface.quadrant_hits(points, labels, visible, grid)
    q, p = (cls >= 0).nonzero(as_tuple=True)
    codes = torch.unique(p * bins + depth[q, p])
    pix, d = codes // bins, codes % bins
    cam = pix // (h * w)
    center = points[cam, d, pix // w % h, pix % w]
    y = cls[:, pix].T
    any_depth = y >= 0
    at_depth = any_depth & (depth[:, pix].T == d[:, None])
    origin = points[cam, d, 0, 0]
    dx = (points[cam, d, 0, 1] - origin) * .25
    dy = (points[cam, d, 1, 0] - origin) * .25
    offsets = torch.stack((-dx - dy, -dx + dy, dx - dy, dx + dy), 1)
    target, hit_cls = lookup(center[:, None] + offsets, labels, visible, grid)
    if not torch.equal(hit_cls[at_depth], y[at_depth]):
        raise ValueError('Projected quadrant order disagrees with first-hit labels')

    def centroid(mask):
        # The projection is affine in image coordinates at fixed depth. Use
        # signed counts so symmetric support gives the exact central ray.
        a, c, e, f = mask.long().unbind(1)  # TL, BL, TR, BR
        return (((e+f-a-c)[:, None] * dx + (c+f-a-e)[:, None] * dy) /
                mask.sum(1, keepdim=True))

    shift = centroid(at_depth)
    # Among valid first hits at this depth, take the modal voxel. Break ties
    # by class support, then original quadrant order. Ties do not affect the
    # all-hit optimum. Class-specific slices use this same shared choice.
    def votes(x):
        return ((x[:, :, None] == x[:, None, :]) & at_depth[:, None, :]).sum(2)

    voxel_count, cls_count = votes(target), votes(y)
    index = (5 * voxel_count + cls_count).masked_fill(~at_depth, -1).argmax(1)
    group = torch.arange(len(index))
    best = center + offsets[group, index]
    destinations = torch.stack((center, center + centroid(any_depth), center + shift,
                                center - shift, best), 1)
    sites, category = lookup(destinations, labels, visible, grid)
    # Each hit participates exactly once. No occupancy prediction is consulted.
    g, j = at_depth.nonzero(as_tuple=True)
    if len(g) != len(p):
        raise ValueError('Hits lost or duplicated during grouping')
    ref = target[g, j, None]
    true = y[g, j]
    same_cell = sites[g] == ref
    same_cls = category[g] == true[:, None]
    same_xy = sites[g] // labels.shape[2] == ref // labels.shape[2]
    if (same_cell & ~same_cls).any():
        raise ValueError('Inconsistent voxel and class hits')
    mixed = y.amax(1) != y.masked_fill(~any_depth, 17).amin(1)
    many_depths = (any_depth & ~at_depth).any(1)
    radius = center[:, :2].norm(dim=1)
    return dict(group=g.numpy(), n_groups=len(group), n=at_depth.sum(1)[g].numpy(),
                radius=radius[g].numpy(), mixed=mixed[g].numpy(), many_depths=many_depths[g].numpy(),
                label=true.numpy(), voxel=same_cell.numpy(), same_xy=same_xy.numpy(),
                visible_class=same_cls.numpy(), outside=(sites[g] < 0).numpy(),
                changed_voxel=(sites[g] != sites[g, :1]).numpy())


def strata(x):
    dynamic = np.isin(x['label'], DYNAMIC)
    far = x['radius'] >= 20.
    subsets = dict(all=np.ones(len(far), bool), near_0_20=~far, far_20_plus=far,
                   mixed=x['mixed'], multiple_depths=x['many_depths'],
                   mixed_multiple_depths=x['mixed'] & x['many_depths'],
                   mixed_far=x['mixed'] & far, dynamic8=dynamic, dynamic8_near=dynamic & ~far,
                   dynamic8_far=dynamic & far, dynamic8_mixed=dynamic & x['mixed'],
                   car=x['label'] == 4, pedestrian=x['label'] == 7,
                   bus_truck=np.isin(x['label'], [3, 10]), road=x['label'] == 11,
                   multi_hit=x['n'] > 1, multi_hit_far=(x['n'] > 1) & far)
    subsets.update({f'hits_{n}': x['n'] == n for n in range(1, 5)})
    return subsets


def frame_counts(data):
    """Each row contains totals for all candidate locations on the same hits."""
    n = data['n_groups']
    if not n:
        return
    g = data['group']
    for subset, take in strata(data).items():
        size = int(take.sum())
        if not size:
            continue
        counts = np.bincount(g[take], minlength=n)
        weight = 1. / counts[g[take]]
        metrics = [np.full(len(METHODS), size), np.full(len(METHODS), np.count_nonzero(counts))]
        for name in ('voxel', 'same_xy', 'visible_class'):
            score = data[name][take]
            metrics.extend((score.sum(0), (weight[:, None] * score).sum(0)))
        metrics.extend(data[name][take].sum(0) for name in ('outside', 'changed_voxel'))
        yield subset, np.stack(metrics, 1)


def report(totals, split):
    for (scene, subset), table in totals.items():
        for method, values in zip(METHODS, table):
            hits, groups, voxel, gv, xy, gxy, cls, gc, outside, changed = values
            yield dict(split=split, scene=scene, subset=subset, oracle_landing=method,
                       hits=int(hits), groups=int(groups),
                       same_voxel_pct=100*voxel/hits, same_xy_pct=100*xy/hits,
                       visible_class_pct=100*cls/hits, group_same_voxel_pct=100*gv/groups,
                       group_same_xy_pct=100*gxy/groups, group_visible_class_pct=100*gc/groups,
                       outside_pct=100*outside/hits, changed_voxel_pct=100*changed/hits)


@torch.inference_mode()
def audit(cache, split):
    torch.set_num_threads(1)
    pack = b.input_cache(cache, mmap=True)
    train, dev = b.scene_split(pack['scenes'], 5)
    ids = train if split == 'train' else dev
    totals = defaultdict(float)
    for i in ids:
        path = Path(pack['gt_paths'][i])
        scene = pack['scenes'][i]
        if path.parent.parent.name != scene:
            raise ValueError('GT scene differs from calibration cache')
        with np.load(path) as gt:
            labels = torch.from_numpy(gt['semantics'])
            mask = torch.from_numpy(gt['mask_camera'].astype(bool))
        pts = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        for subset, values in frame_counts(landing(pts, labels, mask, b.GRID_CFG)):
            totals['all', subset] += values
            totals[scene, subset] += values
    return list(report(totals, split))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    cli.add_argument('--split', choices=('train', 'dev'), default='train')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = audit(args.cache, args.split)
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('GT oracle only: subset, location, hits, exact voxel %, same XY %, visible class %')
    for r in rows:
        if r['scene'] == 'all' and r['subset'] in ('all', 'far_20_plus', 'mixed', 'dynamic8', 'multi_hit'):
            print(r['subset'], r['oracle_landing'], r['hits'],
                  *(round(r[k], 3) for k in ('same_voxel_pct', 'same_xy_pct', 'visible_class_pct')))
