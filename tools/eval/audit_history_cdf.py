"""Train-only test of what the current RGB rays say about yesterday's voxels.

The unit is an old visible car/person voxel, at its world-static location.
The old class selects a score for evaluation only. No motion, visibility,
class or GT is fed to the frozen student. This is not a tracking metric.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_evidence as ev

bench, motion, support = ev.bench, ev.motion, ev.support
CLASSES = (4, 7)
# A higher score always favors clearing. Missing retained bins cast no vote.
METHODS = ('kept_free', 'free', 'free_minus_hit', 'independent', 'joint',
           'neg_independent_hit', 'neg_joint_hit')
OUTSIDE, MASKED, OTHER, SAME, TRACK, EMPTY, VACATED = range(7)


def project(points, s2e, intrinsics):
    """Current LiDAR-time ego XYZ -> indices of valid (voxel, ray, bin).

    Inverts make_frustum_ego. Intrinsics already include resize and PIL
    center correction. A feature cell starts at (stride * i - .5).
    """
    e2s = np.linalg.inv(np.asarray(s2e, dtype=np.float64))
    sensor = points @ e2s[:, :3, :3].transpose(0, 2, 1) + e2s[:, None, :3, 3]
    z = sensor[:, :, 2]
    valid = (z >= bench.D_MIN) & (z < bench.D_MAX)
    camera, voxel = np.nonzero(valid)
    uvz = (sensor @ np.asarray(intrinsics).transpose(0, 2, 1))[camera, voxel]
    uv = uvz[:, :2] / uvz[:, 2:] + .5
    ok = ((uv >= 0) & (uv < [bench.IMG_W, bench.IMG_H])).all(1)
    x, y = np.floor(uv[ok] / bench.DOWNSAMPLE).astype(np.int64).T
    ray = (camera[ok] * bench.FH + y) * bench.FW + x
    d = np.floor((z[camera[ok], voxel[ok]] - bench.D_MIN) / bench.D_STEP)
    return voxel[ok], ray, d.astype(np.int64)


def targets(strata, previous, current):
    """Deduplicate mapped current cells within each old instance, preserve XYZ."""
    now = strata.tracks(current)
    labels = strata.labels[current].numpy()
    visible = strata.masks[current].numpy()
    pose = strata.pose[current]
    for track, (_, world) in strata.tracks(previous).items():
        old = strata.box[previous][track]
        cat = old['class_id']
        idx = np.unique(motion.grid_index(world, pose), axis=0)
        valid = ((idx >= 0) & (idx < labels.shape)).all(1)
        points = motion.ORIGIN + (idx + .5) * motion.STEP
        outcome = np.full(len(idx), OUTSIDE, dtype=np.uint8)
        ix = tuple(idx[valid].T)
        observed, y = visible[ix], labels[ix]
        codes = np.where(observed, OTHER, MASKED)
        codes[observed & (y == cat)] = SAME
        codes[observed & (y == 17)] = EMPTY
        box = strata.box[current].get(track)
        if box is not None:
            inside = motion.inside(motion.world_centres(idx[valid], pose), box)
            codes[(codes == EMPTY) & ~inside] = VACATED
            if track in now:
                ids = np.ravel_multi_index(ix, labels.shape)
                codes[(codes == SAME) & np.isin(ids, now[track][0])] = TRACK
        outcome[valid] = codes
        meta = dict(frame=current, track_id=track, category=cat, status=old['status'] or 'unknown',
                    matched=int(box is not None), old_voxels=len(world),
                    low=int(box is not None and box['visibility_token'] in ('1', '2')))
        yield meta, points, outcome


def ray_terms(dp, conditional, depth, center_in_grid):
    """Per queried ray, compare the joint to its *own* independent marginals.

    dp: rays x D. conditional: rays x D x 2 at classes 4/7. The original
    softmax is over all 17 classes, without renormalizing this subset.
    """
    row = torch.arange(len(dp), device=dp.device)
    hit = dp[row, depth]
    free = bench.pv6.compute_ray_visibility(dp)[0][row, depth]
    live = ((hit > 1. / dp.shape[1]) | (dp.argmax(1) == depth)) & center_in_grid
    marginal = (dp[:, :, None] * conditional).sum(1)
    independent = hit[:, None] * marginal
    paired = hit[:, None] * conditional[row, depth]
    f = free[:, None].expand_as(paired)
    scores = torch.stack([f * live[:, None], f, f - hit[:, None], f - independent,
                          f - paired, -independent, -paired], -1)
    return scores, live


def query(model, pack, i, points, device):
    """Compute both old-class probes before reading labels. Average valid cameras."""
    s2e, K = pack['s2e'][i], pack['K'][i]
    voxel, ray, depth = project(points, s2e.numpy(), K.numpy())
    views = np.bincount(voxel, minlength=len(points))
    scores = np.zeros((len(points), len(CLASSES), len(METHODS)), dtype=np.float64)
    kept = np.zeros(len(points), dtype=bool)
    if not len(ray):
        return scores, views > 0, kept
    # Repeated voxels in the same camera cell reuse its complete distribution.
    rays, inverse = np.unique(ray, return_inverse=True)
    hw, bins = bench.FH * bench.FW, bench.D_BINS
    pix = torch.as_tensor(rays, device=device)
    index = torch.as_tensor(inverse, device=device)
    d = torch.as_tensor(depth, device=device)
    raw = model.depth_conv(pack['feats'][i].float().to(device))
    dp, sv, alpha, u, v = model.lifter.forward_marginal(raw[:, :bins], raw[:, bins:], None)
    p = dp.permute(0, 2, 3, 1).reshape(-1, bins)[pix]
    cells = pix.repeat_interleave(bins)
    ds = torch.arange(bins, device=device).repeat(len(pix))
    q = model.lifter.compute_live_joint_q(
        sv, None, alpha, u, v, cells // hw, ds, cells, cells % hw, bins, hw)
    q = q[:, list(CLASSES)].reshape(len(pix), bins, len(CLASSES))
    # A retained bin can still be clipped if its central ray leaves the grid.
    frustum = bench.make_frustum_ego(s2e, K, device).reshape(-1, bins, hw, 3)
    pos = frustum[pix[index] // hw, d, pix[index] % hw]
    inside = torch.ones_like(d, dtype=torch.bool)
    for j, axis in enumerate('xyz'):
        lo, hi, _ = bench.GRID_CFG[axis]
        inside &= (pos[:, j] >= lo) & (pos[:, j] < hi)
    samples, live = ray_terms(p[index], q[index], d, inside)
    np.add.at(scores, voxel, samples.cpu().numpy())
    kept[voxel[live.cpu().numpy()]] = True
    scores /= np.maximum(views[:, None, None], 1)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite ray scores')
    return scores, views > 0, kept


def auc(positive, negative):
    """Probability a randomly chosen clear voxel outranks a retained one."""
    if not len(positive) or not len(negative):
        return None
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side='left')
    right = np.searchsorted(ordered, positive, side='right')
    return float((left + right).mean() / (2 * len(ordered)))


def compare(scores, clear, same):
    return {name: auc(scores[clear, j], scores[same, j])
            for j, name in enumerate(METHODS)}


def masks(y, view):
    return dict(same=view & ((y == SAME) | (y == TRACK)),
                clear=view & ((y == EMPTY) | (y == VACATED)),
                track=view & (y == TRACK), vacated=view & (y == VACATED),
                masked=view & (y == MASKED), other=view & (y == OTHER))


def describe(y, view, live, score):
    groups = masks(y, view)
    result = dict(mapped=len(y), outside_grid=int((y == OUTSIDE).sum()),
                  no_view=int(((y != OUTSIDE) & ~view).sum()), projected=int(view.sum()))
    for name, group in groups.items():
        n = int(group.sum())
        result[name] = n
        result[name + '_kept'] = int((group & live).sum())
        result[name + '_mean_free'] = float(score[group, METHODS.index('free')].mean()) if n else None
    return result


def report(groups):
    for key, block in sorted(groups.items()):
        seed, scene, category, status = key
        y, view, live, score = (np.concatenate(part) for part in zip(*block))
        subsets = masks(y, view)
        row = dict(seed=seed, scene=scene, category=category, status=status,
                   track_frames=len(block), **describe(y, view, live, score))
        # In the strict comparison require the annotated instance to be
        # present now, and the clear voxel to lie outside its current box.
        for prefix, clear, same in [('all', subsets['clear'], subsets['same']),
                                    ('tracked', subsets['vacated'], subsets['track']),
                                    ('common', subsets['clear'] & live, subsets['same'] & live)]:
            for name, value in compare(score, clear, same).items():
                row[prefix + '_' + name + '_auc'] = value
        # Equal weight per instance-frame with both strict outcomes,
        # avoiding near/far or parked/moving differences across instances.
        within = [compare(s, v & (z == VACATED), v & (z == TRACK))
                  for z, v, _, s in block if (v & (z == VACATED)).any() and (v & (z == TRACK)).any()]
        row['mixed_track_frames'] = len(within)
        for name in METHODS:
            row['within_' + name + '_auc'] = float(np.mean([r[name] for r in within])) if within else None
        yield row


def frame(model, pack, i, previous, strata, device):
    items = list(targets(strata, previous, i))
    if not items:
        return
    points = np.concatenate([x for _, x, _ in items])
    y = np.concatenate([z for _, _, z in items])
    valid = y != OUTSIDE
    score = np.zeros((len(y), len(CLASSES), len(METHODS)))
    view, live = np.zeros((2, len(y)), dtype=bool)
    score[valid], view[valid], live[valid] = query(model, pack, i, points[valid], device)
    start = 0
    for meta, _, z in items:
        span = slice(start, start + len(z))
        start = span.stop
        yield meta, (z, view[span], live[span], score[span, CLASSES.index(meta['category'])])


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records, ids, _, strata = support.train_data()
    pack = torch.load(args.cache, map_location='cpu', weights_only=True)
    if ('segs' in pack or pack['gt_paths'] != [r['gt_path'] for r in records]
            or pack['scenes'] != [r['scene'] for r in records]):
        raise ValueError('Expected the v86 aligned RGB-only cache')
    pairs = [(p, i) for p, i in zip(ids, ids[1:]) if records[p]['scene'] == records[i]['scene']]
    for p, i in pairs:
        if p + 1 != i or not pack['has_prev'][i]:
            raise ValueError('Nonconsecutive history')
        np.testing.assert_allclose(pack['prev2cur'][i].numpy(), records[i]['prev_to_cur'], atol=1e-4)
        # Original index performs the large world-origin subtraction in float32.
        delta = np.linalg.inv(strata.pose[i]) @ strata.pose[p]
        np.testing.assert_allclose(pack['prev2cur'][i].numpy(), delta, atol=1e-3)
    rows, tracks, hashes = [], [], {}
    for path in args.checkpoints:
        name, sid = path.stem.rsplit('_', 1)
        seed = int(sid)
        info = json.loads((path.parent / 'run.json').read_text())
        if (name != 'Real_v86_surface' or seed in hashes or info['train'] != ids
                or info['args']['fold'] != 5 or Path(info['args']['cache']).resolve() != args.cache.resolve()):
            raise ValueError('Expected the two frozen v86 surface students on the same training scenes')
        hashes[seed] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval().to(args.device)
        groups = defaultdict(list)
        for p, i in pairs:
            scene = records[i]['scene']
            for meta, data in frame(model, pack, i, p, strata, args.device):
                tracks.append(dict(seed=seed, scene=scene, **meta, **describe(*data)))
                for label in (scene, 'all'):
                    groups[seed, label, meta['category'], meta['status']].append(data)
        rows.extend(report(groups))
        print('Scored', path.name, flush=True)
    if not rows or set(hashes) != {0, 1}:
        raise ValueError('Need both seeds 0 and 1 and nonempty training observations')
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / 'summary.csv').open('x', newline='') as f:
        ev.write(f, rows)
    with gzip.open(args.out / 'tracks.csv.gz', 'xt', newline='') as f:
        ev.write(f, tracks)
    protocol = dict(checkpoints=hashes, cache=str(args.cache), device=str(args.device), fold=5, pairs=len(pairs),
                    scenes=sorted({records[i]['scene'] for _, i in pairs}),
                    probe='visible old instance, anchored to world, deduplicated per target cell per old track',
                    positive='visible free at current time', negative='visible same old class',
                    masked='in frustum, camera mask false, unknown visibility including possible occlusion',
                    support='any in-view camera with retained center bin in grid',
                    aggregation='mean over valid views, kept_free gives zero for pruned views',
                    interval='one 0.5m camera-Z bin containing the current voxel center',
                    score='free=P(D>d), hit=P(D=d), joint=free-hit*q(c|d), independent=free-hit*sum_D p(D)q(c|D)',
                    comparison='all projected, tracked same instance vs vacated, common kept support, within mixed track-frame')
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs=2, type=Path)
    parser.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
