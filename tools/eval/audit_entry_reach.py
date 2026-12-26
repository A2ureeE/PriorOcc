"""Post-hoc reach of moving entry voxels from two v8.6 student observations.

No fitting, forecast labels or calibrated readout. A/B/C/D are the actual
world-current/world-previous/ego-current/ego-previous query sites. All other
sites are diagnostics: annotation displacements in anchor XY, with either the
deployed acceleration forecast or the measured future planar ego pose.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_support as support
from tools.eval import forecast_paths as paths

motion, bench = support.motion, paths.tr.bench
SHAPE = support.SHAPE
NX, NY, NZ = SHAPE
SIZE = NX * NY * NZ
OFFSETS = np.array([(0, 0)] + [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
METRICS = ('in_grid', 'instance', 'same_class', 'occupied', 'instance_same_class',
           'instance_occupied', 'class_score')


def directions(d):
    """Mirror and quarter-turn preserve the displacement norm and query count."""
    return {'': d, '_reverse': -d, '_rotate': np.stack((-d[:, 1], d[:, 0]), 1)}


def flat_origin(xy, z):
    ij = np.floor((xy - motion.ORIGIN[:2]) / motion.STEP).astype(np.int64)
    valid = ((ij >= 0) & (ij < [NX, NY])).all(1)
    return np.where(valid, (ij[:, 0] * NY + ij[:, 1]) * NZ + z, -1)


def origins(voxels, delta, k, real, actual, cv):
    """Encode the previous frame as a second XYZ grid immediately after now."""
    raw, forecast = paths.ego_motion.unpack(delta)
    if forecast is None:
        raise ValueError('Expected the acceleration rollout')
    z = voxels % NZ
    a, b, _ = paths.indices(delta, k, NX, NY, 'cpu').numpy()[voxels // NZ].T
    out = dict(A=np.where(a >= 0, a * NZ + z, -1),
               B=np.where(b >= 0, SIZE + b * NZ + z, -1),
               C=voxels, D=SIZE + voxels)
    xyz = (np.stack(np.unravel_index(voxels, SHAPE), 1) + .5) * motion.STEP + motion.ORIGIN
    for suffix, pose in [('', forecast[k]), ('_real', real)]:
        base = support.apply(xyz, np.linalg.inv(pose))
        if suffix:
            old = support.apply(base, np.linalg.inv(support.fc.planar(raw)))
            prior = flat_origin(old[:, :2], z)
            out['A_real'] = flat_origin(base[:, :2], z)
            out['B_real'] = np.where(prior >= 0, SIZE + prior, -1)
        for name, shift in [('actual', actual), ('cv', cv)]:
            for control, vector in directions(shift).items():
                out[name + control + suffix] = flat_origin(base[:, :2] - vector, z)
    return out


def neighbours(centres):
    """3x3 XY at unchanged height, with no boundary wrapping or frame mixing."""
    x, y = centres % SIZE // (NY * NZ), centres // NZ % NY
    u = x[..., None] + OFFSETS[:, 0]
    v = y[..., None] + OFFSETS[:, 1]
    valid = (centres[..., None] >= 0) & (u >= 0) & (u < NX) & (v >= 0) & (v < NY)
    offset = (OFFSETS[:, 0] * NY + OFFSETS[:, 1]) * NZ
    return np.where(valid, centres[..., None] + offset, -1)


def evidence(sites, tracks, owners, predictions, category):
    """N x candidates x sites. Require co-location for the joint events.

    predictions[site, field, seed] stores raw argmax and P(car), P(person).
    Missing queries contribute zero, including to the mean of maximum scores.
    """
    valid = sites >= 0
    ix = np.maximum(sites, 0)
    matched = valid & (owners[ix] == tracks[:, None, None])
    label = predictions[ix, 0]
    same = valid[..., None] & (label == category)
    occ = valid[..., None] & (label != 17)
    score = predictions[ix, {4: 1, 7: 2}[category]] * valid[..., None]
    values = np.empty((*sites.shape[:2], label.shape[-1], len(METRICS)), dtype=np.float32)
    values[..., 0] = valid.any(2)[..., None]
    values[..., 1] = matched.any(2)[..., None]
    for col, field in enumerate((same, occ, same & matched[..., None], occ & matched[..., None]), 2):
        values[..., col] = field.any(2)
    values[..., -1] = score.max(2)
    return values


def entrants(strata, prev, i, t, seconds, gap, codes, gates):
    """Entered requires an anchor box. Missing previous boxes exclude only CV."""
    if not .1 < gap < 1.:
        raise ValueError('Bad historical sampling interval')
    result = defaultdict(list)
    ref = strata.pose[i]
    for track, (voxels, world) in strata.tracks(t).items():
        target = strata.box[t][track]
        if target['status'] != 'moving':
            continue
        c = target['class_id']
        now, old = strata.box[i].get(track), strata.box[prev].get(track)
        active = track in strata.tracks(i)
        new = voxels[motion.entered(world, now)]
        gates[c] += [len(voxels), len(voxels) * (now is None), len(new), len(new) * active,
                     len(new) * (old is not None), len(new) * (track in strata.tracks(prev))]
        if not len(new):
            continue
        def centre(box):
            return support.local(box['translation'], ref)[:2]
        origin = centre(now)
        actual = centre(target) - origin
        cv = (origin - centre(old)) * seconds / gap if old else np.zeros(2)
        result[c].append((new, codes[track], active, old is not None, actual, cv))
    for c, rows in result.items():
        ids, *fields = zip(*rows)
        counts = [len(v) for v in ids]
        selected = np.concatenate(ids)
        if np.unique(selected).size != selected.size:
            raise ValueError('Overlapping instance assignments')
        yield (c, selected, *(np.repeat(field, counts, axis=0) for field in fields))


def accumulate(totals, key, queries, tracks, active, paired, owners, predictions):
    """ABCD and ABCD+probe measure unions, never the score of a trained fusion."""
    names = list(queries)
    sites = neighbours(np.stack(list(queries.values()), 1))
    # On this strict subset all directions, poses and history have nine samples.
    common = paired & (sites >= 0).all((1, 2))
    subsets = dict(all=np.ones_like(paired), paired=paired, common=common, visible=active & paired)
    for budget in (1, 9):
        values = evidence(sites[:, :, :budget], tracks, owners, predictions, key[1])
        baseline = values[:, :4].max(1, keepdims=True)
        probes = [j for j, name in enumerate(names) if name.startswith(('actual', 'cv'))]
        real = values[:, [names.index(n) for n in ('A_real', 'B_real', 'C', 'D')]].max(1, keepdims=True)
        merged = np.concatenate((values, baseline, real, np.maximum(baseline, values[:, probes])), 1)
        labels = names + ['ABCD', 'ABCD_real'] + ['ABCD+' + names[j] for j in probes]
        for subset, keep in subsets.items():
            if not keep.any():
                continue
            sums = merged[keep].sum(0, dtype=np.float64)
            n = int(keep.sum())
            for name, data in zip(labels, sums):
                if subset == 'all' and 'cv' in name:
                    continue
                queries_per_voxel = budget * (5 if '+' in name else 4 if name.startswith('ABCD') else 1)
                total = totals[(*key, subset, budget, name, queries_per_voxel)]
                total[:, 0] += n
                total[:, 1:] += data


def summarize(totals):
    for (scene, c, k, subset, sites, name, budget), data in sorted(totals.items()):
        for seed, (n, *counts) in enumerate(data):
            row = dict(scene=scene, category=c, step=k, seed=seed, subset=subset,
                       sites=sites, method=name, queries=budget, entered=int(n))
            stats = dict(zip(METRICS, counts))
            stats['geometry_only'] = stats['occupied'] - stats['same_class']
            stats['instance_geometry_only'] = stats['instance_occupied'] - stats['instance_same_class']
            row.update({key + '_pct': round(float(100 * v / n), 6) for key, v in stats.items()})
            yield row


def snapshot(obs, frame, strata, codes):
    """Read the two dense outputs before any future track lookup."""
    owner = np.zeros(SIZE, np.int32)
    for track, (voxels, _) in strata.tracks(frame).items():
        owner[voxels] = codes[track]
    fields = [torch.stack((p.argmax(-1).to(p.dtype), p[..., 4], p[..., 7]), -1) for p in obs]
    pred = torch.stack(fields, -1).reshape(SIZE, 3, 2).cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError('Invalid probabilities')
    return owner, pred


def write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records, ids, anchors, strata = support.train_data()
    pack = torch.load(args.cache, map_location='cpu', weights_only=True, mmap=True)
    if ('segs' in pack or args.cache.name != 'v86_rgb.pt' or pack['scenes'] != [r['scene'] for r in records]
            or pack['gt_paths'] != [r['gt_path'] for r in records]):
        raise ValueError('Expected the matching v86 RGB cache')
    streams, hashes = [], []
    weights = sorted(args.checkpoints, key=lambda p: p.name)
    if [p.name for p in weights] != [f'Real_v86_surface_{s}.pth' for s in range(2)]:
        raise ValueError('Expected v86_surface seeds 0 and 1')
    for ckpt in weights:
        info = json.loads((ckpt.parent / 'run.json').read_text())
        cfg = info['args']
        if (info['train'] != ids or cfg['fold'] != 5 or 'Real_v86_surface' not in cfg['variants']
                or Path(cfg['cache']).resolve() != args.cache.resolve()):
            raise ValueError('Mismatched training split, model or cache')
        model = bench.RealV7BenchModel('Real_v86_surface', pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        streams.append(paths.observations(model.cuda().eval(), pack, ids, 'acceleration'))
        hashes.append(hashlib.sha256(ckpt.read_bytes()).hexdigest())
    times = paths.frame_times(pack)
    codes = {tr: j + 1 for j, tr in enumerate(sorted(set().union(*strata.box.values())))}
    totals = defaultdict(lambda: np.zeros((2, 1 + len(METRICS)), np.float64))
    coverage = defaultdict(lambda: np.zeros(6, np.int64))
    seen = []
    for j, pair in enumerate(zip(*streams)):
        if any(o[0] != j for o in pair):
            raise ValueError('Prediction streams out of sync')
        i = ids[j]
        now = snapshot([o[1][1] for o in pair], i, strata, codes)
        if j in anchors:
            prev = ids[j-1]
            scene = records[i]['scene']
            seen.append(j)
            delta = pair[0][2]
            owners, predictions = [np.concatenate(a) for a in zip(now, history)]
            for k in range(1, 5):
                t = ids[j+k]
                if records[t]['scene'] != scene or records[prev]['scene'] != scene:
                    raise ValueError('Cross-scene anchor')
                real = support.fc.planar(np.linalg.inv(strata.pose[t]) @ strata.pose[i])
                gates = {c: coverage[scene, c, k] for c in (4, 7)}
                groups = entrants(strata, prev, i, t, k * .5, times[i] - times[prev], codes, gates)
                for c, voxels, tracks, active, paired, true, cv in groups:
                    query = origins(voxels, delta, k, real, true, cv)
                    accumulate(totals, (scene, c, k), query, tracks, active, paired, owners, predictions)
        history = now
    if seen != list(anchors) or not totals:
        raise ValueError('Incomplete training replay')
    overall = defaultdict(lambda: np.zeros((2, 1 + len(METRICS)), np.float64))
    for (_, *key), values in totals.items():
        overall[('all', *key)] += values
    args.out.mkdir(exist_ok=False, parents=True)
    write(args.out / 'summary.csv', list(summarize(overall)))
    write(args.out / 'scenes.csv', list(summarize(totals)))
    write(args.out / 'coverage.csv', [
        dict(scene=s, category=c, step=k, target=int(n), missing_anchor_box=int(m),
             entered=int(e), anchor_visible=int(a), previous_box=int(p), previous_visible=int(v))
        for (s, c, k), (n, m, e, a, p, v) in sorted(coverage.items())])
    protocol = dict(checkpoint_sha256=hashes, fold=5, frames=len(ids), anchors=len(anchors),
                    ego='acceleration', real='measured future planar pose, same height index',
                    actual='annotated future minus anchor XY centre in anchor axes',
                    cv='annotated anchor minus previous XY scaled by 0.5*k / past LiDAR dt',
                    paired='previous box available', visible='paired and anchor track visible',
                    common='paired, all methods have all nine on-grid sites',
                    sites='one centre or 3x3 XY, outside centre means no query',
                    unions='ABCD+ methods always add one probe to unchanged forecast ABCD',
                    scores='max FP16 class probability across sites, invalid=0, voxel-weighted percent',
                    instance='visible GT voxel in the same unique oriented instance box',
                    joint='same queried voxel must satisfy both conditions')
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print('Scored', len(anchors), 'anchors,', sum(v[2] for v in coverage.values()), 'entry voxels per seed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs=2)
    parser.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
