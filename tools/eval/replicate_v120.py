"""Recompute fold-5 paired scores. The optional spatial replay runs on CPU only.

Pass report directories as positional arguments to compare the first against
each remaining one. No arguments selects the original v120 comparison panel.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np


REPORT = Path('experiment_reports')
RUNS = ('v109_both', 'v109_shift', 'v106_plain', 'v112_plain', 'v96_both')
SCENES = {'scene-0103': range(39, 79), 'scene-0553': range(79, 120),
          'scene-0796': range(202, 242), 'scene-0916': range(242, 283)}
TRAIN = ['scene-' + s for s in ('0061', '0655', '0757', '1077', '1094', '1100')]
IDS = [i for frames in SCENES.values() for i in frames]
INDEX = {i: j for j, i in enumerate(IDS)}
SCENE = np.array([s for s in SCENES for _ in SCENES[s]])
VALID = {i for frames in SCENES.values() for i in frames[2:-4]}
NAMES = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
         'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
         'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation')
MOVABLE = [2, 3, 4, 5, 6, 7, 9, 10]
FLAT = 12
FIXED = 'fixed_flux'
HEADER = ['seed', 'scene', 'anchor', 'target', 'method', 'step'] + [
    f'gt{i}_pred{j}' for i in range(18) for j in range(18)]


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def checkpoint(folder, seed, weights_root):
    configs = list(folder.glob(f'Real_*_{seed}.json'))
    if len(configs) != 1:
        raise ValueError(f'Expected one route JSON per seed in {folder}, got {len(configs)}')
    stem = configs[0].stem
    variant = stem.rsplit('_', 1)[0]
    parent = weights_root / (variant.split('_')[1] + '_geometry')
    path = parent / (stem + '.pth')
    meta = json.loads(configs[0].read_text())
    routes = meta['routes']
    if (meta['model'] != variant or meta['seed'] != seed or meta['fold'] != 5
            or meta['train_scenes'] != TRAIN or meta['train_anchors'] != 206
            or meta['ego'] != 'acceleration' or meta['epochs'] != 8 or meta['samples'] != 2048
            or routes[FIXED] != dict(semantic=routes['flux'], occupancy=routes['dual'])):
        raise ValueError(f'Inconsistent fold or temporal protocol: {stem}')
    training = json.loads((parent / 'run.json').read_text())
    args = training['args']
    config = dict(fold=5, epochs=6, lr=.001, first_seed=0, n_seeds=2, cache='work_dirs/v86_rgb.pt')
    if (training['val'] != IDS or training['train'] != sorted(set(range(404)) - set(IDS))
            or any(args[k] != value for k, value in config.items())
            or meta['sha256'] != training['checkpoints'][path.name]
            or meta['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f'Inconsistent training or weights: {stem}')
    return path, meta


def read_counts(path, reference, methods=(FIXED, 'current')):
    """[target, seed, horizon, GT, prediction]. Empty slots are ineligible targets."""
    matrices = {m: np.zeros((len(IDS), 2, 5, 18, 18), dtype=np.int64)
                for m in methods}
    seen = set()
    with gzip.open(path, 'rt') as f:
        rows = csv.reader(f)
        if next(rows) != HEADER:
            raise ValueError('Wrong order of confusion matrix cells')
        for row in rows:
            seed, scene, anchor, target, method, step = row[:6]
            if method not in matrices:
                continue
            s, i, t, k = map(int, (seed, anchor, target, step))
            key = method, s, i, k
            if (key in seen or s not in (0, 1) or k not in range(5) or scene not in SCENES
                    or i not in SCENES[scene] or t != i + k or (k and i not in VALID)):
                raise ValueError(f'Invalid or duplicate prediction: {row[:6]}')
            cm = np.asarray(row[6:], dtype=np.int64).reshape(18, 18)
            gt = cm.sum(1)
            if (cm.min() < 0 or cm.max() > 640000 or not 0 < cm.sum() <= 640000
                    or not np.array_equal(reference.setdefault(t, gt), gt)):
                raise ValueError(f'Target support mismatch: {row[:6]}')
            matrices[method][INDEX[t], s, k] = cm
            seen.add(key)
    if len(seen) != len(matrices) * 2 * (len(IDS) + 4 * len(VALID)):
        raise ValueError(f'Missing frame or horizon: {path}')
    return matrices


def hits_union(cm):
    """Seventeen semantic ratios and binary occupancy as the last channel."""
    tp = cm.diagonal(axis1=-2, axis2=-1).copy()
    union = cm.sum(-1) + cm.sum(-2) - tp
    tp[..., -1] = cm[..., :-1, :-1].sum((-1, -2))
    union[..., -1] = cm.sum((-1, -2)) - cm[..., -1, -1]
    return tp, union


def iou(cm):
    tp, union = hits_union(cm)
    return 100. * tp / np.maximum(1, union)


def endpoints(steps):
    """Keep all leading axes, replace [step, class] by [task, class]."""
    return np.stack((steps[..., 0, :], steps[..., 1:, :].mean(-2)), axis=-2)


def miou(cm):
    return endpoints(iou(cm))[..., :17].mean(-1)


def contributions(a, b):
    """Exact symmetric decomposition of a pooled IoU difference over target frames.

    dI = (dTP - mean(I) * dUnion) / mean(Union) for I on a 0..1 scale.
    Both terms in the numerator are additive over disjoint subgroups. No subset
    is rescored here. A zero union in both runs contributes zero.
    """
    ta, ua = hits_union(a)
    tb, ub = hits_union(b)
    scores = iou(a.sum(0)) + iou(b.sum(0))
    parts = (200. * (ta - tb) - scores * (ua - ub)) / np.maximum(1, (ua + ub).sum(0))
    np.testing.assert_allclose(parts.sum(0), iou(a.sum(0)) - iou(b.sum(0)), atol=1e-10, rtol=0)
    return parts


def swap_scenes(a, b):
    """Re-pool raw counts after exchanging the whole scene, with both seeds together."""
    slices = [SCENE == s for s in SCENES]
    left, right = (np.stack([data[mask].sum(0) for mask in slices]) for data in (a, b))
    for bits in product((0, 1), repeat=len(slices)):
        swap = np.asarray(bits, dtype=bool)
        ca = left[~swap].sum(0) + right[swap].sum(0)
        cb = right[~swap].sum(0) + left[swap].sum(0)
        yield ''.join(map(str, bits)), (miou(ca) - miou(cb)).mean(0)


def window_mask(scene, first, last, purge):
    """Target deletion or conservative deletion of any touching evaluation clip."""
    targets = np.asarray(IDS)[:, None]
    steps = np.arange(5)
    if first not in SCENES[scene] or last not in SCENES[scene] or last < first:
        raise ValueError('Invalid scene interval')
    if purge:
        anchors = targets - steps
        # Current may use past odometry. Future tasks share one legal 3+4 anchor.
        left = anchors - 2
        right = anchors + (steps > 0) * 4
    else:
        left = right = np.broadcast_to(targets, (len(IDS), 5))
    return (SCENE[:, None] == scene) & (left <= last) & (right >= first)


def leave_windows(a, windows):
    """Summed [target, seed, step, GT, pred] after each window exclusion."""
    keep = np.asarray([~window_mask(*w, purge) for w in windows for purge in (False, True)])
    sums = np.einsum('wtk,tskij->wskij', keep.astype(np.int64), a)
    return miou(sums).mean(1).reshape(len(windows), 2, 2)


def validate_scores(folder, matrices, metadata):
    """Use metrics.csv solely as a check against independently recomputed estimates."""
    methods = set(matrices)
    observed = set()
    valid = np.array([i in VALID for i in IDS])
    pooled = {m: a.sum(0) for m, a in matrices.items()}
    for m, a in matrices.items():
        pooled[m][:, 0] = a[valid, :, 0].sum(0)
    if metadata[0]['model'] != metadata[1]['model']:
        raise ValueError(f'Mismatched variants for seed 0 and 1 in {folder}')
    with (folder / 'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            m, s, scope = r['method'], int(r['seed']), r['scene']
            if m not in methods or scope not in ('all', 'full_3d'):
                continue
            k = int(2 * float(r['seconds']))
            key = m, s, scope, k
            full = scope == 'full_3d'
            if (key in observed or r['model'] != metadata[s]['model']
                    or r['checkpoint_sha256'] != metadata[s]['sha256']
                    or int(r['anchors']) != (len(IDS) if full else len(VALID))
                    or k not in range(1 if full else 5) or float(r['seconds']) != .5 * k):
                raise ValueError(f'Inconsistent score metadata: {folder}, {key}')
            observed.add(key)
            cm = matrices[m][:, s, 0].sum(0) if full else pooled[m][s, k]
            v = iou(cm)
            actual = [v[:17].mean(), v[MOVABLE].mean(), v[7], v[-1]]
            logged = [float(r[q]) for q in ('miou17', 'dynamic8', 'ped', 'geo')]
            np.testing.assert_allclose(actual, logged, rtol=0, atol=1e-8)
    if len(observed) != len(matrices) * 2 * 6:
        raise ValueError('Incomplete metrics')


def describe(x, prefix=''):
    return {prefix + '3d': x[0], prefix + '4d': x[1]}


def summaries(run, method, a):
    steps = iou(a.sum(0))
    targets = a[:, 0].sum((-1, -2)).min(1) > 0
    if targets.sum() != 126:
        raise ValueError('Unexpected common targets')
    same = miou(a[targets].sum(0))
    for seed in (0, 1, 'mean'):
        c = steps.mean(0) if seed == 'mean' else steps[seed]
        task = endpoints(c)
        yield dict(run=run, method=method, seed=seed,
                   **describe(task[:, :17].mean(1), 'miou_'),
                   **describe(task[:, MOVABLE].mean(1), 'movable_'),
                   **describe(task[:, 7], 'pedestrian_'), **describe(task[:, 12], 'flat_'),
                   **describe(task[:, 17], 'geo_'),
                   **describe(same.mean(0) if seed == 'mean' else same[seed], 'same_target_'),
                   **{f'step{k}': c[k, :17].mean() for k in range(1, 5)})


def flat_counts(pair, a, b, parts, scope, start, end):
    """Raw class-12 TP/FP in a target interval and its contribution to global mIoU."""
    def fields(x):
        return np.stack((x[..., FLAT, :].sum(-1), x[..., FLAT, FLAT],
                         x[..., :, FLAT].sum(-1) - x[..., FLAT, FLAT],
                         x[..., FLAT, 13], x[..., 13, FLAT],
                         x[..., FLAT, 11], x[..., 11, FLAT]), -1)

    def add_future(x):
        return np.concatenate([x, x[:, 1:].mean(1, keepdims=True)], axis=1)

    ya, yb = add_future(fields(a)), add_future(fields(b))
    terms = add_future(parts[..., FLAT]) / 17
    for seed in (0, 1):
        for k, step in enumerate([0, 1, 2, 3, 4, 'future_mean']):
            gt, tp, fp = ya[seed, k, :3]
            _, bt, bf = yb[seed, k, :3]
            d = ya[seed, k] - yb[seed, k]
            yield dict(**pair, scope=scope, first_target=start, last_target=end, seed=seed,
                       step=step, gt=gt, tp=tp, fp=fp, base_tp=bt, base_fp=bf,
                       delta_tp=tp-bt, delta_fp=fp-bf, contribution_pp=terms[seed, k],
                       delta_flat_to_sidewalk=d[3], delta_sidewalk_to_flat=d[4],
                       delta_flat_to_road=d[5], delta_road_to_flat=d[6])


def contrast(pair, a, b, rows):
    totals = a.sum(0), b.sum(0)
    effect = endpoints(iou(totals[0]) - iou(totals[1]))
    parts = contributions(a, b)
    full = effect[..., :17].mean(-1)
    for c, label in enumerate(NAMES):
        delta = effect[..., c]
        drop = np.delete(effect[..., :17], c, axis=-1).mean(-1)
        rows['classes'].append(dict(**pair, label_id=c, label=label,
                                    **describe(delta.mean(0), 'delta_'),
                                    **describe(delta.mean(0) / 17, 'contribution_'),
                                    **describe(delta[0], 'seed0_'), **describe(delta[1], 'seed1_'),
                                    **describe(drop.mean(0), 'other16_')))
    rows['flat'].extend(flat_counts(pair, *totals, parts.sum(0), 'all', '', ''))
    for scene, ids in SCENES.items():
        blocks = [np.asarray(ids)] + list(np.array_split(ids, 4))
        for j, block in enumerate(blocks):
            mask = np.isin(IDS, block)
            scope = scene if j == 0 else f'{scene}/Q{j}'
            left, right, share = (v[mask].sum(0) for v in (a, b, parts))
            only = miou(left) - miou(right)
            omitted = miou(totals[0] - left) - miou(totals[1] - right)
            attr = endpoints(share)
            rows['subsets'].append(dict(
                **pair, scope=scope, first_target=block[0], last_target=block[-1],
                **describe(only.mean(0), 'only_'), **describe(omitted.mean(0), 'without_'),
                **describe(omitted[0], 'without_seed0_'), **describe(omitted[1], 'without_seed1_'),
                **describe(attr[..., :17].mean((0, 2)), 'contribution_'),
                **describe(attr[..., FLAT].mean(0) / 17, 'flat_contribution_')))
            rows['flat'].extend(flat_counts(pair, left, right, share, scope, block[0], block[-1]))
    perms = list(swap_scenes(a, b))
    for mask, vector in perms:
        rows['swaps'].append(dict(**pair, swap_bits=mask, **describe(vector, 'delta_')))
    v = np.stack([x for _, x in perms])
    np.testing.assert_allclose(v, -v[::-1], rtol=0, atol=1e-10)
    flat_out = np.delete(effect[..., :17], FLAT, axis=-1).mean(-1)
    rows['contrasts'].append(dict(
        **pair, **describe(full.mean(0), 'delta_'), **describe(full[0], 'seed0_'),
        **describe(full[1], 'seed1_'), **describe(flat_out.mean(0), 'no_flat_'),
        **describe(flat_out[0], 'no_flat_seed0_'), **describe(flat_out[1], 'no_flat_seed1_'),
        **describe((v >= v[0] - 1e-10).sum(0), 'upper_of_16_'),
        **describe((np.abs(v) >= np.abs(v[0]) - 1e-10).sum(0), 'two_sided_of_16_')))


def audit(out, folders, pairs, weights_root, counts_only=False):
    rows = {name: [] for name in ('scores', 'contrasts', 'classes', 'subsets', 'flat',
                                  'swaps', 'windows', 'inputs')}
    reference, fixed, deleted = {}, {}, {}
    windows = [(s, i, i + 9) for s, frames in SCENES.items() for i in frames[:-9]]
    for folder in folders:
        run = folder.name
        path = folder / 'counts.csv.gz'
        matrices = read_counts(path, reference, (FIXED,) if counts_only else (FIXED, 'current'))
        if counts_only:
            metadata = [dict(seed=s, calibration='unchecked', sha256='unchecked') for s in (0, 1)]
        else:
            metadata = [checkpoint(folder, s, weights_root)[1] for s in (0, 1)]
            validate_scores(folder, matrices, metadata)
        for d in metadata:
            rows['inputs'].append(dict(run=run, seed=d['seed'], calibration=d['calibration'],
                                       checkpoint=d['sha256'], counts=hashlib.sha256(path.read_bytes()).hexdigest()))
        for method, a in matrices.items():
            rows['scores'].extend(summaries(run, method, a))
        fixed[run] = matrices[FIXED]
        deleted[run] = leave_windows(fixed[run], windows)
    if len({r['calibration'] for r in rows['inputs']}) != 1:
        raise ValueError('Different calibration or cache namespace')
    for candidate, base in pairs:
        pair = dict(candidate=candidate, base=base)
        contrast(pair, fixed[candidate], fixed[base], rows)
        for (s, start, end), (direct, purged) in zip(windows, deleted[candidate] - deleted[base]):
            rows['windows'].append(dict(**pair, scene=s, start=start, end=end,
                                        **describe(direct, 'without_'), **describe(purged, 'purged_')))
    out.mkdir(exist_ok=False)
    for key, records in rows.items():
        save(out / (key + '.csv'), records)
    for r in rows['contrasts']:
        print(r['candidate'], r['base'], *(round(r[k], 5) for k in
              ('delta_3d', 'delta_4d', 'no_flat_3d', 'no_flat_4d')))


def scene_coordinates(pack, reference):
    """Report distances and repeat exposure after registering to the first ego pose."""
    rows = []
    for scene, ids in SCENES.items():
        pose = np.eye(4)
        xy, ego, displacement = [], [], []
        for i in ids:
            if pack['scenes'][i] != scene:
                raise ValueError('Unexpected scene order')
            if i != ids[0]:
                pose = pose @ np.linalg.inv(pack['prev2cur'][i].numpy().astype(float))
            ego.append(pose[:2, 3])
            with np.load(pack['gt_paths'][i], allow_pickle=False) as p:
                labels = p['semantics']
                mask = p['mask_camera'].astype(bool) & (labels < 18)
            if not np.array_equal(np.bincount(labels[mask], minlength=18), reference[i]):
                raise ValueError(f'GT archive differs from camera mask for {i}')
            xyz = np.argwhere(mask & (labels == FLAT)) * .4 + [-39.8, -39.8, -.8]
            first = xyz @ pose[:3, :3].T + pose[:3, 3]
            xy.append(first[:, :2])
            if len(first):
                displacement.append(np.abs(first - xyz).max())
        coords = np.concatenate(xy)
        span = np.ptp(ego, axis=0)
        rows.append(dict(scene=scene, frames=len(ids), gt_voxel_frames=len(coords),
                         path_xy_m=np.linalg.norm(np.diff(ego, axis=0), axis=1).sum(),
                         span_x_m=span[0], span_y_m=span[1],
                         max_axis_gt_displacement_m=max(displacement, default=0.),
                         cells_xy_04m=len(np.unique(np.floor(coords / .4), axis=0))))
    return rows


def max_square(grid, side):
    """First maximum in row-major order. Coordinates are inclusive lower corners."""
    if grid.ndim != 2 or not 1 <= side <= min(grid.shape):
        raise ValueError('Invalid square size')
    prefix = np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = prefix[side:, side:] - prefix[side:, :-side] - prefix[:-side, side:] + prefix[:-side, :-side]
    return np.unravel_index(sums.argmax(), sums.shape)


def select_regions(path):
    """Select once with seed 0 at step zero. Use the same boxes for all comparisons."""
    gt, difference = np.zeros((2, 200, 200), dtype=np.int64)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row['seed'] != '0' or row['step'] != '0':
                continue
            site = int(row['x']), int(row['y'])
            if row['run'] == 'v109_both':
                gt[site] += int(row['gt'])
                difference[site] += int(row['tp'])
            elif row['run'] == 'v106_plain':
                difference[site] -= int(row['tp'])
    if gt.sum() != 9713 or difference.max() <= 0:
        raise ValueError('Missing spatial replay for scene-0553')
    return [(source, size, *max_square(grid, size))
            for source, grid in [('gt', gt), ('delta_tp', difference)] for size in (5, 10, 20)]


def region_rows(run, seed, archive, full, boxes, regions, scene):
    """Keep archived scores for three scenes and use CPU for all of 0553 on both sides."""
    other = archive[SCENE != scene, seed].sum(0)
    original = archive[:, seed].sum(0)
    hybrid = other + full
    for (source, side, x, y), cm in zip(regions, boxes):
        kept = hybrid - cm
        if (full - cm).min() < 0:
            raise ValueError('Region larger than scene')
        def details(matrix, prefix):
            tp = matrix[:, FLAT, FLAT]
            fp = matrix[:, :, FLAT].sum(1) - tp
            gt = matrix[:, FLAT, :].sum(1)
            values = endpoints(np.stack((tp, fp, gt), -1))
            return {**describe(values[:, 0], prefix + 'tp_'),
                    **describe(values[:, 1], prefix + 'fp_'),
                    **describe(values[:, 2], prefix + 'gt_')}
        yield dict(run=run, seed=seed, selection=source, side_m=round(side * .4, 1),
                   ix=x, iy=y, x_min_m=round(x * .4 - 40., 1), y_min_m=round(y * .4 - 40., 1),
                   **details(full, 'scene_'), **details(cm, 'box_'),
                   **describe(miou(original), 'archive_'), **describe(miou(hybrid), 'hybrid_'),
                   **describe(miou(kept), 'removed_'),
                   **describe(endpoints(iou(kept))[:, FLAT], 'remaining_flat_'))


def spatial_replay(out, folders, weights_root, regions=None):
    """Reconstruct class-12 locations missing from the archived confusion matrices."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.eval import forecast_paths as fp

    torch.set_num_threads(1)
    b = fp.tr.bench
    pack = b.input_cache(weights_root / 'v86_rgb.pt', mmap=True)
    if 'segs' in pack:
        raise ValueError('Requires RGB-only cache')
    times = fp.frame_times(pack)
    scene = 'scene-0553'
    ids = SCENES[scene]
    _, eligible = fp.tr.fc.chronology(pack, list(ids))
    if {ids[j] for j in eligible} != VALID.intersection(ids):
        raise ValueError('Changed chronology')
    reference, comparisons, cells, cropped = {}, [], [], []
    regions = regions or []
    labels, selected = {}, {}
    for i in ids:
        with np.load(pack['gt_paths'][i], allow_pickle=False) as p:
            gt = p['semantics'].ravel()
            selected[i] = np.flatnonzero(p['mask_camera'].ravel() & (gt < 18))
            labels[i] = gt[selected[i]].astype(np.int32)
    for folder in folders:
        run = folder.name
        archive = read_counts(folder / 'counts.csv.gz', reference, (FIXED,))[FIXED]
        if not comparisons:
            poses = scene_coordinates(pack, reference)
            # An affine transformation attains its extrema on the box's corners.
            corners = np.array(list(product((-40., 40.), (-40., 40.), (-1., 5.4))))
            pose = np.eye(4)
            maximum = 0.
            for i in ids[1:]:
                pose = pose @ np.linalg.inv(pack['prev2cur'][i].numpy().astype(float))
                err = corners @ pose[:3, :3].T + pose[:3, 3] - corners
                maximum = max(maximum, float(np.abs(err).max()))
            if maximum >= .2:
                raise ValueError('Raw indices no longer register to the same 0.4 m grid')
            print('Maximum axis drift at scene corners (m)', maximum, flush=True)
        for seed in range(2):
            path, meta = checkpoint(folder, seed, weights_root)
            fp.check_inputs(meta, pack)
            net = b.RealV7BenchModel(meta['model'], pack['depth_w'], pack['depth_b']).eval()
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            head = fp.PathHead.restore(FIXED, meta['routes'][FIXED]).eval()
            counts = np.zeros((5, 3, 200, 200), dtype=np.int64)
            full = np.zeros((5, 18, 18), dtype=np.int64)
            boxes = np.zeros((len(regions), 5, 18, 18), dtype=np.int64)
            with torch.inference_mode():
                for j, i in enumerate(ids):
                    pts = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
                    now = net(pack['feats'][i], pts)[0].softmax(-1).half().contiguous()
                    if j == 0:
                        previous = torch.zeros_like(now)
                    delta = np.eye(4) if not j else pack['prev2cur'][i].numpy()
                    if j >= 2:
                        delta = fp.ego_motion.extrapolate(pack['prev2cur'][i-1:i+1].numpy(),
                                                         np.diff(times[i-2:i+1]), 'acceleration')
                    for k in range(5 if i in VALID else 1):
                        t = i + k
                        table = fp.indices(delta, k, 200, 200, 'cpu')
                        obs = previous, now
                        pred = torch.cat([head.decide(fp.query(obs, table, v), k)
                                          for v in torch.from_numpy(selected[t]).split(32768)]).numpy()
                        y = labels[t]
                        cm = np.bincount(18 * y + pred, minlength=324).reshape(18, 18)
                        if regions:
                            full[k] += cm
                            u, v = np.divmod(selected[t] // 16, 200)
                            for box, (_, side, x, z) in zip(boxes, regions):
                                inside = (u >= x) & (u < x+side) & (v >= z) & (v < z+side)
                                codes = 18 * y[inside] + pred[inside]
                                box[k] += np.bincount(codes, minlength=324).reshape(18, 18)
                        diff = cm - archive[INDEX[t], seed, k]
                        comparisons.append(dict(run=run, seed=seed, anchor=i, target=t, step=k,
                                                cm_half_l1=np.abs(diff).sum() // 2,
                                                tp_diff=diff[FLAT, FLAT],
                                                fp_diff=diff[:, FLAT].sum() - diff[FLAT, FLAT]))
                        if not regions:
                            actual, hit = y == FLAT, pred == FLAT
                            for dst, keep in zip(counts[k], (actual, actual & hit, ~actual & hit)):
                                dst += np.bincount(selected[t][keep] // 16, minlength=40000).reshape(200, 200)
                    previous = now
            if regions:
                cropped.extend(region_rows(run, seed, archive, full, boxes, regions, scene))
            for k, grid in enumerate(counts):
                for x, y in np.argwhere(grid.sum(0) > 0):
                    gt, tp, false = grid[:, x, y]
                    cells.append(dict(run=run, seed=seed, step=k, x=x, y=y, gt=gt, tp=tp, fp=false))
            print('Replayed', run, seed, flush=True)
    out.mkdir(exist_ok=False)
    save(out / 'exposure.csv', poses)
    save(out / 'cpu_minus_archive.csv', comparisons)
    if regions:
        save(out / 'regions.csv', cropped)
    else:
        save(out / 'flat_xy.csv', cells)
    (out / 'replay.json').write_text(json.dumps(dict(
        scene=scene, device='cpu', threads=1, torch=torch.__version__,
        corner_axis_bound_m=maximum, xy_index_origin_m=-40., xy_pitch_m=.4), indent=2) + '\n')


def panel(folders, include_v111=False):
    if folders:
        names = [p.name for p in folders]
        if len(set(names)) != len(names):
            raise ValueError('Run directories must have distinct names')
        if include_v111:
            raise ValueError('Use either an explicit folder list or the default panel with --include-v111')
        return folders, [(names[0], ref) for ref in names[1:]]
    extra = ('v111_shared', 'v111_range', 'v111_height', 'v111_joint') if include_v111 else ()
    pairs = list(combinations(RUNS, 2))
    pairs.extend((run, base) for run in extra
                 for base in ('v96_both', 'v109_both', 'v112_plain', 'v106_plain'))
    return [REPORT / run for run in RUNS + extra], pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='*', type=Path, help='Candidate folder followed by reference folders')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--replay', action='store_true', help='Read local RGB checkpoints and GT on CPU')
    action.add_argument('--regions', type=Path, help='Remove squares selected using a replay flat_xy.csv')
    action.add_argument('--counts-only', action='store_true',
                        help='Fixed-flux counts only. Skip model, metadata and published metric checks.')
    parser.add_argument('--out', type=Path, help='Choose a fresh report directory')
    parser.add_argument('--weights-root', type=Path, default=Path('work_dirs'))
    parser.add_argument('--include-v111', action='store_true', help='Require all four additional runs')
    args = parser.parse_args()
    folders, pairs = panel(args.folders, args.include_v111)
    if args.out and args.out.exists():
        parser.error('Select a new --out directory')
    if args.regions:
        spatial_replay(args.out or REPORT / 'v120_regions', folders, args.weights_root,
                       select_regions(args.regions))
    elif args.replay:
        spatial_replay(args.out or REPORT / 'v120_spatial', folders, args.weights_root)
    else:
        if not pairs:
            parser.error('Provide a candidate and at least one reference folder')
        audit(args.out or REPORT / 'v120_replication', folders, pairs, args.weights_root, args.counts_only)
