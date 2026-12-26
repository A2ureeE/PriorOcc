"""Causal 3+4 Occ3D-mini baselines. No future pose is an inference input.

Archives contain XYZ class IDs in each frame's own ego coordinates. Scoring
uses the future frame's camera mask, never a mask propagated from the anchor.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_priorocc_v7 import bench, summary

DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
STATIC = np.zeros(256, dtype=bool)
STATIC[:18] = True
STATIC[list(DYNAMIC)] = False
STEP = .4


def valid_anchors(scenes, times):
    times = np.asarray(times)
    anchors = []
    for i in range(2, len(scenes)-4):
        t = times[i-2:i+5]
        if (len(set(scenes[i-2:i+5])) == 1 and np.all(np.diff(t) > 0)
                and np.all(np.abs(t - times[i] - .5*np.arange(-2, 5)) <= .3)):
            anchors.append(i)
    return anchors


def planar(transform):
    yaw = np.arctan2(transform[1, 0], transform[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, transform[0, 3]], [s, c, transform[1, 3]], [0., 0., 1.]])


def warp(volume, transform, fill=17):
    """Sample old labels at new voxel centres. Transform maps old -> new."""
    nx, ny = volume.shape[:2]
    inv = np.linalg.inv(transform)
    x = np.arange(nx)[:, None] + .5 - nx / 2
    y = np.arange(ny) + .5 - ny / 2
    i, j = (np.floor(a*x + b*y + t/STEP + n/2).astype(int)
            for (a, b, t), n in zip(inv[:2], (nx, ny)))
    keep = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    out = volume[i.clip(0, nx-1), j.clip(0, ny-1)]
    out[~keep] = fill
    return out


def components(volume, label):
    binary = volume == label
    bev = binary.any(axis=2)
    ids, n = ndimage.label(bev, np.ones((3, 3)))
    if not n:
        return np.empty((0, 2)), []
    centers = np.array(ndimage.center_of_mass(bev, ids, np.arange(1, n+1)))
    pieces = []
    for k, box in enumerate(ndimage.find_objects(ids), 1):
        x, y, z = np.nonzero(binary[box] & (ids[box] == k)[..., None])
        pieces.append((x+box[0].start, y+box[1].start, z))
    return centers, pieces


def mutual_matches(current, previous):
    if not len(current) or not len(previous):
        return {}
    distances = cdist(current, previous)
    reverse = distances.argmin(axis=0)
    return {i: current[i]-previous[j] for i, j in enumerate(distances.argmin(axis=1))
            if reverse[j] == i}


def trajectories(old, last, now):
    for label in DYNAMIC:
        centers, parts = components(now, label)
        if not len(centers):
            continue
        one = mutual_matches(centers, components(last, label)[0])
        two = mutual_matches(centers, components(old, label)[0])
        for i in sorted(one.keys() & two.keys()):
            # Least squares velocity with the current position as a hard constraint.
            velocity = (one[i] + 2*two[i])/5.
            speed = np.linalg.norm(velocity)
            if speed >= .5 and np.linalg.norm(two[i]-2*one[i]) <= speed:
                yield label, parts[i], velocity


def forecast(frames, transforms):
    """Three predictions and two observed deltas only. Index 0 is the present."""
    first, second, now = frames
    prev, delta = map(planar, transforms)
    old = warp(first, delta @ prev, fill=255)
    last = warp(second, delta, fill=255)
    # Only accept consistent, in-grid, non-dynamic history. Free is a valid vote.
    mask = (old == last) & STATIC[last] & STATIC[now]
    fused = np.where(mask, last, now)
    paths = list(trajectories(old, last, now))
    background = fused.copy()
    for _, part, _ in paths:
        background[part] = 17
    result = dict(hold=[now]*5, inertia=[now], memory=[fused], motion=[fused])
    nx, ny = now.shape[:2]
    for k in range(1, 5):
        pose = np.linalg.matrix_power(delta, k)
        result['inertia'].append(warp(now, pose))
        result['memory'].append(warp(fused, pose))
        advected = background.copy()
        for label, (x, y, z), v in paths:
            dx, dy = np.rint(k*v).astype(int)
            i, j = x + dx, y + dy
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            pos = i[ok], j[ok], z[ok]
            advected[pos] = np.where(STATIC[advected[pos]], label, advected[pos])
        result['motion'].append(warp(advected, pose))
    return result


def chronology(pack, ids):
    paths = [Path(pack['gt_paths'][i]) for i in ids]
    samples = json.loads((paths[0].parents[3] / 'v1.0-mini' / 'sample.json').read_text())
    records = {s['token']: s for s in samples}
    series = [records[p.parent.name] for p in paths]
    scenes = [pack['scenes'][i] for i in ids]
    for j in range(1, len(ids)):
        if scenes[j] == scenes[j-1] and (series[j-1]['next'] != series[j]['token']
                or not pack['has_prev'][ids[j]] or ids[j] != ids[j-1]+1):
            raise ValueError(f'Discontinuous frames at {ids[j]}')
    anchors = valid_anchors(scenes, [s['timestamp'] / 1e6 for s in series])
    if not anchors:
        raise ValueError('No 3+4 sequences')
    return scenes, anchors


def archive(root, name, seed, ids, scenes, mode='clean'):
    with (root / 'audit.csv').open() as src:
        row, = [r for r in csv.DictReader(src) if (r['model'], r['mode'], r['readout'], r['scene'],
                int(r['seed'])) == (name, mode, 'joint', 'all', seed)]
    with np.load(root / f'{name}_{seed}_{mode}.npz') as f:
        np.testing.assert_array_equal(f['ids'], ids)
        np.testing.assert_array_equal(f['scenes'], scenes)
        pred = f['pred']
    if pred.shape != (len(ids), 200, 200, 16) or pred.dtype != np.uint8 or pred.max() > 17:
        raise ValueError('Invalid prediction volume')
    return pred, row['checkpoint_sha256']


def metrics(cm):
    c = np.asarray(DYNAMIC)
    hits = cm.diagonal()[c]
    union = cm.sum(0)[c] + cm.sum(1)[c] - hits
    return dict(**summary(cm), dynamic8=100*(hits/union.clip(min=1)).mean(),
                matched_accuracy=100*cm.diagonal()[:-1].sum()/max(1, cm[:-1, :-1].sum()))


def run(args):
    pack, _, ids, labels, masks = bench.load_mini(args.cache, args.fold)
    scenes, anchors = chronology(pack, ids)
    poses = pack['prev2cur'][ids].numpy()
    del pack
    targets = []
    for i in ids:
        y = labels[i].numpy().ravel()
        ix = np.flatnonzero(masks[i].numpy().ravel() & (y < 18))
        targets.append((ix, 18*y[ix].astype(np.int32)))
    del labels, masks
    print(len(anchors), 'anchors on', sorted(set(scenes)), flush=True)
    args.out.mkdir(exist_ok=False, parents=True)
    with gzip.GzipFile(filename=str(args.out/'counts.csv.gz'), mode='wb', mtime=0) as buf, \
            io.TextIOWrapper(buf, newline='') as text, (args.out/'metrics.csv').open('x', newline='') as f:
        raw = csv.writer(text, lineterminator='\n')
        raw.writerow(['seed','scene','anchor','target','method','step'] +
                     [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        writer = None
        for seed in args.seeds:
            full, sha = archive(args.replay, args.model, seed, ids, scenes)
            if args.model in bench.STUDENT_VARIANTS:
                single = full
            else:
                single, ref = archive(args.no_history, args.model+'_nohistory', seed, ids, scenes)
                if ref != sha:
                    raise ValueError('Different history ablation weights')
            totals = {}
            for j in anchors:
                # The first prediction must not use t-3. The other two consume
                # only a single cached, non-recursive BEV from t-2 or t-1.
                seq = forecast((single[j-2], full[j-1], full[j]), poses[j-1:j+1])
                if single is not full:
                    seq['single_inertia'] = [single[j]] + [
                        warp(single[j], np.linalg.matrix_power(planar(poses[j]), k)) for k in range(1, 5)]
                for name, volumes in seq.items():
                    for k, pred in enumerate(volumes):
                        ix, base = targets[j+k]
                        cm = np.bincount(base+pred.ravel()[ix], minlength=324).reshape(18, 18)
                        raw.writerow([seed, scenes[j], ids[j], ids[j+k], name, k, *cm.ravel()])
                        for scene in ('all', scenes[j]):
                            key = scene, name, k
                            totals[key] = totals.get(key, 0) + cm
            for (scene, name, k), cm in totals.items():
                n = sum(scene in ('all', scenes[j]) for j in anchors)
                row = dict(model=args.model, seed=seed, scene=scene, anchors=n, method=name,
                           seconds=.5*k, **metrics(cm), checkpoint_sha256=sha)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                if scene == 'all':
                    print(seed, name, k, *(round(row[x], 4) for x in ('miou17','geo','dynamic8','ped')), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    ap.add_argument('--fold', type=int, default=5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--model', default='Real_v73_conditional',
                    choices=('Real_v73_conditional', *bench.STUDENT_VARIANTS))
    ap.add_argument('--replay', required=True, type=Path)
    ap.add_argument('--no-history', type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    if not args.no_history and args.model not in bench.STUDENT_VARIANTS:
        ap.error('--no-history is needed to avoid reading a fourth frame')
    run(args)
