"""Frozen, train-only feasibility of exchanging a false retained depth for a missed surface.

The GT oracle can select at most one swap per stride-16 camera cell. This is
not an inference rule, a training run, or an occupancy prediction. No teacher
class names are used. Ground truth supplies both sides of each exchange.

All category counts refer to the rescued surface. A hit is deduplicated by
(camera cell, depth, class). A projectable hit lands on that class in the
visible GT grid at the *centre* of the cell. A new voxel was not touched by
any live centre ray of any camera before the intervention. A matched budget
uses the smaller positive-gate count per frame for both teacher orientations
and a seeded uniform random subset of the same geometry-eligible swaps.
"""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_teacher_edges as edges
from tools.eval import eval_real_nuscenes_v7 as bench

VARIANT = 'Real_v96_both'
METHODS = ('geometry', 'aligned', 'rotated', 'matched_random', 'matched_aligned', 'matched_rotated')


def ray_rows(x):
    """[camera, depth, row, col] -> [camera*row*col, depth]."""
    return x.permute(0, 2, 3, 1).reshape(-1, x.size(1))


def live_bins(p):
    """Exact strict threshold and forced argmax of lift_compact_v7 before domain cropping."""
    return (p > 1./p.size(1)).scatter_(1, p.argmax(1, keepdim=True), True)


def centre_grid(points, gt, mask, grid):
    """Mirror the lift's XY index bounds and raw Z half-open interval."""
    ix, iy, iz = [((points[..., k]-grid[a][0])/grid[a][2]).floor().long()
                  for k, a in enumerate('xyz')]
    nx, ny, nz = gt.shape
    z0, z1, _ = grid['z']
    valid = ((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) &
             (points[..., 2] >= z0) & (points[..., 2] < z1))
    flat = ((ix*ny + iy)*nz + iz.clamp(0, nz-1)).masked_fill(~valid, -1)
    voxels = ray_rows(flat)
    visible = (voxels >= 0) & mask.flatten()[voxels]
    labels = gt.flatten()[voxels].long().masked_fill(~visible, -1)
    return voxels, labels


def evidence(hits, soft):
    """Teacher TV across different surfaces minus TV within the same surface."""
    depth, category = hits
    a, b = torch.triu_indices(4, 4, 1)
    valid = (category[a] >= 0) & (category[b] >= 0)
    different = category[a] != category[b]
    gap = (depth[a]-depth[b]).abs() >= edges.GAP
    cross, within = valid & different & gap, valid & ~different & ~gap
    eligible = (cross.any(0) & within.any(0))
    participating = torch.stack([cross[(a == k) | (b == k)].any(0) for k in range(4)])
    q = soft.float()
    if ((q.sum(1)-1).abs().max() > .002 or not torch.isfinite(q).all() or (q < 0).any()):
        raise ValueError('Expected the unpooled soft teacher grid')
    tv = edges.pair_tv(q/q.sum(1, keepdim=True))
    # Match audit_teacher_edges.scores' within-cell rotation, TL BL TR BR.
    order = torch.tensor([1, 3, 0, 2])
    ids = torch.zeros(4, 4, dtype=torch.long)
    ids[a, b] = ids[b, a] = torch.arange(6)
    rotated = tv[ids[order[a], order[b]]]

    def contrast(scores):
        def average(which):
            return (scores*which).sum(0)/which.sum(0).clamp_min(1)
        return (average(cross)-average(within)).clamp_min(0)*eligible
    return participating & eligible, contrast(tv), contrast(rotated)


def candidates(p, labels, hits, participating, lidar):
    """Use the largest missed probability and smallest expendable live probability."""
    depth, category = hits
    quad, row = (category >= 0).nonzero(as_tuple=True)
    d, c = depth[quad, row], category[quad, row].long()
    live = live_bins(p)
    visible = labels[row, d] == c
    missed = visible & ~live[row, d]
    eligible = missed & participating[quad, row]
    accept = torch.zeros_like(live)
    accept[row[eligible], d[eligible]] = True
    donate = (labels == 17) & live
    # Preserve the forced peak, every valid quadrant hit and the real LiDAR depth.
    donate.scatter_(1, p.argmax(1, keepdim=True), False)
    donate[row, d] = False
    lidar = lidar.flatten()
    measured = (lidar >= bench.D_MIN) & (lidar < bench.D_MAX)
    bins = ((lidar[measured]-bench.D_MIN)/bench.D_STEP).long().clamp(0, p.size(1)-1)
    donate[measured.nonzero().flatten(), bins] = False
    cells = (accept.any(1) & donate.any(1)).nonzero().flatten()
    pos = p.masked_fill(~accept, -1).argmax(1)[cells]
    neg = p.masked_fill(~donate, torch.inf).argmin(1)[cells]

    def unique(mask):
        key = (row[mask]*p.size(1) + d[mask])*17 + c[mask]
        return key.unique() % 17
    stats = dict(hits=unique(torch.ones_like(visible)), projectable=unique(visible),
                 missed=unique(missed), missed_mixed=unique(eligible))
    return live, (cells, pos, neg), stats


def selections(cells, aligned, rotated, seed):
    a, r = aligned[cells], rotated[cells]
    n = min(int((a > 0).sum()), int((r > 0).sum()))
    random_order = torch.randperm(len(cells), generator=torch.Generator().manual_seed(seed))
    # Stable random tie breaking shared across both teacher orientations.
    def highest(scores):
        order = torch.argsort(scores[random_order], descending=True, stable=True)
        return random_order[order[:n]]
    return (torch.arange(len(cells)), (a > 0).nonzero().flatten(), (r > 0).nonzero().flatten(),
            random_order[:n], highest(a), highest(r))


def exchange(p, live, voxels, labels, pair):
    """Reevaluate pruning after the oracle swap and check actual depth-bin identities."""
    cells, pos, neg = pair
    changed = p.clone()
    changed[cells, pos], changed[cells, neg] = p[cells, neg], p[cells, pos]
    after = live_bins(changed) & (voxels >= 0)
    before = live & (voxels >= 0)
    expected = before.clone()
    expected[cells, pos] = True
    expected[cells, neg] = False
    if (not torch.equal(after, expected) or not torch.equal(before.sum(1), after.sum(1)) or
            not torch.allclose(p.sum(1), changed.sum(1)) or
            not (labels[cells, neg] == 17).all() or not ((labels[cells, pos] >= 0) &
                                                        (labels[cells, pos] < 17)).all()):
        raise ValueError('Invalid probability transfer or changed live budget')
    return before, after


def measure(p, voxels, labels, hits, teacher, lidar, seed):
    participating, aligned, rotated = evidence(hits, teacher)
    live, pair, stats = candidates(p, labels, hits, participating, lidar)
    before, after = exchange(p, live, voxels, labels, pair)
    cells, pos, _ = pair
    # The check above applies to every subset because exchanges occupy disjoint rays.
    covered = torch.zeros(int(voxels.max())+1, dtype=torch.bool)
    covered[voxels[before]] = True
    new = ~covered[voxels[cells, pos]]
    totals = dict(ray_cells=p.size(0), live_pre_crop=int(live.sum()), live_before=int(before.sum()),
                  live_after_geometry=int(after.sum()), visible_free_before=int((before & (labels == 17)).sum()),
                  visible_free_after_geometry=int((after & (labels == 17)).sum()))
    picks = selections(cells, aligned, rotated, seed)
    for method, ids in zip(METHODS, picks):
        stats[method+'_swaps'] = labels[cells[ids], pos[ids]]
        fresh = ids[new[ids]]
        key = voxels[cells[fresh], pos[fresh]]*17 + labels[cells[fresh], pos[fresh]]
        stats[method+'_new_voxels'] = key.unique() % 17
    by_class = {k: torch.bincount(v, minlength=17).numpy() for k, v in stats.items()}
    return by_class, totals


def pct(a, b):
    return round(100*a/b, 4) if b else ''


def summarize(key, counts, totals):
    seed, scene = key
    for category in ['all', *range(17)]:
        def read(k):
            data = counts[k]
            return int(data.sum() if category == 'all' else data[category])
        values = {k: read(k) for k in counts}
        row = dict(seed=seed, scene=scene, category=category,
                   **{k: v if category == 'all' else '' for k, v in totals.items()}, **values)
        row['retained_projectable'] = values['projectable'] - values['missed']
        for method in METHODS:
            count = values[method+'_swaps']
            row[method+'_missed_pct'] = pct(count, values['missed'])
            row[method+'_new_per_swap_pct'] = pct(values[method+'_new_voxels'], count)
        yield row


def model_for(path, pack):
    bench.verify_fold(path, 5)
    model = bench.RealV7BenchModel(VARIANT, pack['depth_w'], pack['depth_b'])
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.eval()


@torch.inference_mode()
def run(args):
    if args.out.exists() or os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Expected a fresh report and CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(1)
    pack = bench.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    train, _ = bench.scene_split(pack['scenes'], 5)
    if 'segs' in pack or len(train) != 242:
        raise ValueError('Expected fold 5 RGB features without segmentation inputs')
    city, _ = bench.city_supervision.load(Path('work_dirs/v106_teacher.pt'), train, pack['gt_paths'])
    models = [model_for(Path(f'work_dirs/v96_geometry/{VARIANT}_{seed}.pth'), pack) for seed in (0, 1)]
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(17, dtype=np.int64)))
    totals = defaultdict(lambda: defaultdict(int))
    for j, i in enumerate(train):
        scene = pack['scenes'][i]
        if j == 0 or scene != pack['scenes'][train[j-1]]:
            print('Training scene', scene, flush=True)
        feat = bench.frame_features(pack, i, 'cpu', VARIANT)
        points = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(pack['gt_paths'][i], allow_pickle=False) as target:
            gt = torch.from_numpy(target['semantics'])
            mask = torch.from_numpy(target['mask_camera'].astype(bool))
        hits = bench.surface.quadrant_hits(points, gt, mask, bench.GRID_CFG)
        voxels, labels = centre_grid(points, gt, mask, bench.GRID_CFG)
        for seed, model in enumerate(models):
            raw = model.depth_conv(feat.float())
            dp = model.lifter.forward_marginal(raw[:, :bench.D_BINS], raw[:, bench.D_BINS:], None)[0]
            stats, frame = measure(ray_rows(dp), voxels, labels, hits, city[i][1], pack['lidar_d'][i], i)
            for scope in (scene, 'all'):
                key = seed, scope
                for k, value in stats.items():
                    counts[key][k] += value
                for k, value in frame.items():
                    totals[key][k] += value
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    rows = [row for key in sorted(counts) for row in summarize(key, counts[key], totals[key])]
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote', args.out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v107_swap.csv'))
    run(parser.parse_args())
