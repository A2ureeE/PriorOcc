"""Paired outer scene holdouts of half-second motion on fold-5 train only.

The frozen experiment holds out both scenes for velocity fitting only. A
four-scene spatial refit can call the same functions with its own models.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import io
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import motion_probe_v119 as probe
from tools.eval import transport_probe_v119 as tp

bench, fp = probe.bench, tp.fp
FOLDS = {'A': ('scene-0061', 'scene-0655'), 'B': ('scene-0757', 'scene-1094'),
         'C': ('scene-1077', 'scene-1100')}
SCENES = {name: group for group, pair in FOLDS.items() for name in pair}
MODES = tp.MODES


def initialize(seed):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU only. Set CUDA_VISIBLE_DEVICES=-1')
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def split(meta, fold):
    if set(r['scene'] for r in meta) != set(SCENES):
        raise ValueError('Expected only the six fold-5 training scenes')
    held = np.array([r['scene'] in FOLDS[fold] for r in meta])
    return np.flatnonzero(~held), np.flatnonzero(held)


def fit_velocity(x, meta, fold, v, epochs=probe.EPOCHS):
    train, test = split(meta, fold)
    grouped = [dict(r, scene=SCENES[r['scene']]) for r in meta]
    if {grouped[j]['scene'] for j in train} != set(FOLDS) - {fold} or not len(test):
        raise ValueError('Incomplete outer training split')
    return probe.fit(x, grouped, fold, v, 2, epochs=epochs)


def ego_group(delta):
    if np.linalg.norm(delta[:2, 3]) < probe.STEP:
        return 'slow'
    yaw = np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))
    return 'turn' if abs(yaw) >= 1. else 'straight'


def displacement(strata, i, track, first, last):
    src = strata.box[first][track]['translation']
    dst = strata.box[last][track]['translation']
    return ((np.asarray(dst) - src) @ strata.pose[i][:3, :3])[:2]


def motion_groups(strata, i, track, status, gap):
    """Post-prediction only. The future center defines the actual turn."""
    if status != 'moving':
        return status, status
    if track not in strata.box[i]:
        return 'new', 'new'
    if track not in strata.box[i-1]:
        return 'missing_history', 'missing_history'
    past = displacement(strata, i, track, i-1, i)
    future = displacement(strata, i, track, i, i+1)
    a, b = np.linalg.norm(past), np.linalg.norm(future)
    speed = 'fast' if a / gap >= 5. else 'slower'
    if min(a, b) < probe.STEP:
        return speed, 'short'
    angle = np.degrees(np.arccos(np.clip(past @ future / (a*b), -1., 1.)))
    return speed, 'turn' if angle >= 15. else 'straight'


def transitions(y, pred, category):
    hit, correct = pred == category, y == category
    gain, loss = hit & ~hit[:1], ~hit & hit[:1]
    return np.stack([(gain & correct).sum(1), (loss & correct).sum(1),
                     (gain & ~correct).sum(1), (loss & ~correct).sum(1)], 1)


def report(hist, frames, changes):
    groups = defaultdict(list)
    for j, r in enumerate(frames):
        for scope in ('all', 'fold-' + r['fold'], r['scene'], 'ego-' + r['ego']):
            groups[scope].append(j)
    for scope, indices in sorted(groups.items()):
        counts = hist[indices].sum(0)
        edits = changes[indices].sum(0)
        for j, category in enumerate(tp.MOBILE):
            for m, (mode, cm) in enumerate(zip(MODES, counts)):
                correct = cm[category, category]
                total, predicted = cm[category].sum(), cm[:, category].sum()
                fp_count = predicted - correct
                add_tp, lost_tp, add_fp, lost_fp = edits[j, m]
                if (add_tp - lost_tp != correct - counts[0, category, category]
                        or add_fp - lost_fp != fp_count - counts[0, :, category].sum()
                        + counts[0, category, category]):
                    raise ValueError('Unexpected TP or FP transitions')
                yield dict(scope=scope, category=category, mode=mode, frames=len(indices),
                           miou17=tp.metric(cm)['miou17'], geo=tp.metric(cm)['geo'],
                           iou_pct=100.*correct/max(total+fp_count, 1),
                           gt=total, predicted=predicted, tp=correct, fp=fp_count,
                           precision_pct=100.*correct/predicted if predicted else None,
                           recall_pct=100.*correct/total if total else None,
                           add_tp=add_tp, lost_tp=lost_tp, add_fp=add_fp, lost_fp=lost_fp)


@dataclass
class Data:
    pack: dict
    ids: list
    anchors: set
    strata: object
    times: list
    meta: list
    xy: dict


def load_data():
    pack = bench.input_cache(probe.CACHE, mmap=True)
    records, ids, anchors, strata = probe.old.support.train_data()
    if (pack['gt_paths'] != [r['gt_path'] for r in records]
            or pack['scenes'] != [r['scene'] for r in records]
            or {pack['scenes'][i] for i in ids} != set(SCENES)
            or ids != bench.scene_split(pack['scenes'], 5)[0] or len(anchors) != 206
            or any(ids[j-2:j+2] != list(range(ids[j]-2, ids[j]+2)) for j in anchors)
            or {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)):
        raise ValueError('Need fold-5 train frames, relative poses and RGB-only cache')
    times, meta, xy, _ = probe.sites(pack, ids, records, strata)
    split(meta, 'A')
    return Data(pack, ids, set(anchors), strata, times, meta, xy)


def frozen(d, seed):
    tag = f'{probe.MODEL}_{seed}'
    checkpoint = probe.GEOMETRY / (tag + '.pth')
    route = Path('experiment_reports/v109_both') / (tag + '.json')
    meta = json.loads(route.read_text())
    run = json.loads((probe.GEOMETRY / 'run.json').read_text())
    if (meta['fold'] != 5 or meta['seed'] != seed or meta['model'] != probe.MODEL
            or meta['sha256'] != probe.digest(checkpoint) or set(meta['train_scenes']) != set(SCENES)
            or run['train'] != d.ids or meta['ego'] != 'acceleration'):
        raise ValueError('Unexpected spatial or route weights')
    fp.check_inputs(meta, d.pack)
    model = bench.RealV7BenchModel(probe.MODEL, d.pack['depth_w'], d.pack['depth_b']).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    fixed = fp.PathHead.restore('fixed_flux', meta['routes']['fixed_flux']).eval()
    return model, fixed, {str(path): probe.digest(path) for path in (checkpoint, route)}


@dataclass
class Observation:
    j: int
    i: int
    scene: str
    raw: torch.Tensor
    old: torch.Tensor
    desc: torch.Tensor
    history: list
    delta: torch.Tensor
    odom: object


def observe(d, model, scenes):
    """Chronological stream. No labels or tracks are read here."""
    pack, ids = d.pack, d.ids
    history, last, previous = [], None, None
    for j, i in enumerate(ids):
        scene = pack['scenes'][i]
        if scene not in scenes:
            continue
        if scene != last:
            history, last, previous = [], scene, None
        s2e, intrinsics = pack['s2e'][i], pack['K'][i]
        feat = pack['feats'][i].float()
        pts = bench.make_frustum_ego(s2e, intrinsics, 'cpu')
        raw = model.forward_frame(feat, None, pts)[0][0].softmax(-1).half().contiguous()
        ctx = model.depth_conv(feat)[:, bench.D_BINS:]
        desc = probe.descriptor(probe.old.columns(raw), ctx, model.lifter.s_vis(ctx), s2e, intrinsics)
        delta = pack['prev2cur'][i]
        odom = None
        if j in d.anchors:
            if len(history) != 2:
                raise ValueError('Broken history')
            recent = ids[j-2:j+1]
            odom = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                             np.diff([d.times[r] for r in recent]), 'acceleration')
        yield Observation(j, i, scene, raw, previous, desc, history, delta, odom)
        history = [(desc, d.times[i], delta)] + history[:1]
        previous = raw


def sample_paths(d, obs, training, rng, samples):
    if obs.scene not in training:
        return
    targets = d.ids[obs.j:obs.j+5]
    if len(targets) != 5 or any(d.pack['scenes'][i] != obs.scene for i in targets):
        raise ValueError('Cross-scene route target')
    for k, target in enumerate(targets):
        truth = d.strata.labels[target].flatten()
        keep = d.strata.masks[target].flatten() & (truth < 18)
        pick = torch.as_tensor(rng.choice(np.flatnonzero(keep.numpy()), 2048, replace=False))
        table = fp.indices(obs.odom, k, 200, 200, 'cpu')
        samples[k].append((fp.query((obs.old, obs.raw), table, pick), truth[pick].long()))


@torch.no_grad()
def collect(d, model, v, route_training=(), seed=0):
    """Features are site-local and use no across-scene normalization or fitting."""
    total = sum(r['pillars'] for r in d.meta)
    x = torch.empty((total, len(v), 2*probe.WIDTH), dtype=torch.float16)
    start, offset = time.monotonic(), 0
    rng = np.random.default_rng(seed)
    samples = [[] for _ in range(5)]
    for obs in observe(d, model, SCENES):
        if not obs.history:
            print('extract', obs.scene, round(time.monotonic()-start, 2), flush=True)
            continue
        i = obs.i
        if len(d.xy[i]):
            aligned = probe.align_history(obs.history, d.times[i], obs.delta)
            for xy in d.xy[i].split(256):
                block = probe.volume(obs.desc, aligned, xy, v)
                if not torch.isfinite(block).all():
                    raise ValueError('Invalid features')
                x[offset:offset+len(xy)] = block.half()
                offset += len(xy)
        if obs.j in d.anchors:
            sample_paths(d, obs, route_training, rng, samples)
    if offset != total:
        raise ValueError('Incomplete extraction')
    sets = []
    for part in samples:
        if part:
            a, b = zip(*part)
            sets.append((torch.cat(a), torch.cat(b)))
    return x, sets


def fit_heads(d, x, folds, v):
    heads, predictions, metadata, params = {}, [], [], {}
    groups = np.repeat([SCENES[r['scene']] for r in d.meta], [r['pillars'] for r in d.meta])
    for fold in folds:
        head = fit_velocity(x, d.meta, fold, v)
        heads[fold] = head
        params[fold] = dict(train=sorted(set(SCENES)-set(FOLDS[fold])), test=list(FOLDS[fold]),
                            parameters={key: val.tolist() for key, val in head.named_parameters()})
        selected = np.flatnonzero(groups == fold)
        with torch.no_grad():
            for ix in torch.from_numpy(selected).split(512):
                predictions.append(probe.spatial_median(head(x[ix].float()), v).numpy())
        metadata.extend(r for r in d.meta if SCENES[r['scene']] == fold)
    return heads, np.concatenate(predictions), metadata, params


def region_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        for scope in ('all', 'fold-'+r['fold'], r['scene'], 'ego-'+r['ego'],
                      'speed-'+r['speed'], 'path-'+r['turn']):
            groups[scope, r['category'], r['status'], r['region']].append(r)
    for (scope, category, status, region), items in sorted(groups.items()):
        counts = {key:sum(r[key] for r in items) for key in ('voxels', *MODES)}
        yield dict(scope=scope, category=category, status=status, region=region,
                   tracks=len({r['track'] for r in items}), instances=len(items), **counts)


def trace_motion(d, obs, now, xy, velocity, selected, pred, frame):
    """Only after making the decisions, group selected sources by real track.

    Entry and vacancy denominators include tracks for which no matched source
    was visible. Estimated directions are measured on true current pillars
    intersected with the independent student's top-1 class selection.
    """
    i = obs.i
    selected = selected.numpy()
    speed_map = torch.zeros(200, 200, 2)
    speed_map[xy[:, 0], xy[:, 1]] = velocity
    winner = now.argmax(-1)
    cache = {}
    for track, c, status, region, cells in d.strata.subsets(i, i+1):
        if track not in cache:
            speed, turn = motion_groups(d.strata, i, track, status, d.times[i]-d.times[i-1])
            diag = dict(speed=speed, turn=turn, current=0, active=0, shifted=0,
                        better=0, worse=0, true_m=None, epe_m=None, reverse_m=None)
            current = d.strata.tracks(i).get(track)
            if current is not None:
                pillars = np.unique(current[0] // 16)
                candidate = (winner.reshape(-1, 16)[pillars] == c).any(1)
                movement = speed_map.reshape(-1, 2)[pillars][candidate].numpy() * .5
                truth = displacement(d.strata, i, track, i, i+1)
                diag.update(current=len(pillars), active=len(movement), true_m=float(np.linalg.norm(truth)))
                if len(movement):
                    f = np.linalg.norm(movement-truth, axis=1)
                    r = np.linalg.norm(-movement-truth, axis=1)
                    diag.update(shifted=int(np.round(movement/probe.STEP).any(1).sum()),
                                better=int((f<r).sum()), worse=int((f>r).sum()),
                                epe_m=float(f.mean()), reverse_m=float(r.mean()))
            cache[track] = diag
        idx = np.searchsorted(selected, cells)
        if not np.array_equal(selected[idx], cells):
            raise ValueError('Missing visible track sites')
        hits = (pred[:, idx] == c).sum(1)
        yield dict(scene=obs.scene, fold=frame['fold'], ego=frame['ego'], anchor=i,
                   category=c, status=status, track=track, region=region, voxels=len(cells),
                   **dict(zip(MODES, hits)), **cache[track])


@torch.no_grad()
def evaluate(d, model, fixed, heads, v, out):
    scenes = {s for group in heads for s in FOLDS[group]}
    hist, frames, edits, tracks = [], [], [], []
    checks = 0
    max_mass_gap = 0.
    start = time.monotonic()
    for obs in observe(d, model, scenes):
        if not obs.history:
            print('evaluate', obs.scene, round(time.monotonic()-start, 2), flush=True)
        if obs.j not in d.anchors:
            continue
        fold = SCENES[obs.scene]
        old, now = tp.normalized(obs.old), tp.normalized(obs.raw)
        xy, velocity, weight = tp.estimate(now, obs.desc, obs.history, d.times[obs.i], obs.delta,
                                           v, heads[fold])
        shared = tp.matched_weight(now, xy, velocity, 1, weight)
        patches = {m:tp.shifted(now, xy, velocity, 1, m, shared) for m in MODES[1:]}
        mass = [value[2] for value in patches.values()]
        values = [r[k] for r in mass for k in ('debit', 'delivered')]
        if not np.allclose(values, values[0], rtol=1.e-5, atol=1.e-5) or any(r['outside'] for r in mass):
            raise ValueError('Unequal admitted mass across control arms')
        max_mass_gap = max(max_mass_gap, max(values)-min(values))
        table = fp.indices(obs.odom, 1, 200, 200, 'cpu')
        # The predictor is pointwise and all motion decisions are now final.
        target = obs.i + 1
        label = d.strata.labels[target].flatten()
        selected = (d.strata.masks[target].flatten() & (label < 18)).nonzero().flatten()
        pred = torch.cat([tp.predict((old, now), table, s, fixed, 1, patches)
                          for s in selected.split(16384)], 1)
        subset = selected[::257]
        check = fixed.decide(fp.query((obs.old, obs.raw), table, subset), 1)
        if not torch.equal(pred[0, ::257], check):
            raise ValueError('Fixed-flux parity failed')
        checks += len(check)
        truth, pred = label[selected].numpy(), pred.numpy()
        hist.append(tp.confusion(truth, pred))
        edits.append(np.stack([transitions(truth, pred, c) for c in tp.MOBILE]))
        frame = dict(scene=obs.scene, fold=fold, anchor=obs.i, target=target, ego=ego_group(obs.delta.numpy()),
                     candidate_count=len(xy), moved_mass=values[0], visible=len(truth))
        frames.append(frame)
        tracks.extend(trace_motion(d, obs, now, xy, velocity, selected, pred, frame))
    expected = {d.ids[j] for j in d.anchors if d.pack['scenes'][d.ids[j]] in scenes}
    if set(r['anchor'] for r in frames) != expected or len(frames) != len(expected):
        raise ValueError('Wrong anchor support')
    hist, edits = np.stack(hist), np.stack(edits)
    tables = dict(frames=frames, metrics=report(hist, frames, edits), regions=region_summary(tracks))
    for name, rows in tables.items():
        probe.write_csv(out / (name + '.csv'), rows)
    with gzip.GzipFile(filename=str(out/'tracks.csv.gz'), mode='xb', mtime=0) as buffer, \
            io.TextIOWrapper(buffer, newline='') as f:
        writer = csv.DictWriter(f, list(tracks[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(tracks)
    np.savez_compressed(out/'counts.npz', hist=hist, transitions=edits)
    for r in region_summary(tracks):
        if r['scope']=='all' and r['status']=='moving' and r['region']=='entered':
            print('entered', r['category'], r['voxels'], *[round(100*r[m]/r['voxels'], 4) for m in MODES])
    return dict(reference_sites=checks, max_mass_gap=max_mass_gap, anchors=len(frames),
                visible=int(hist[:, 0].sum()), seconds=time.monotonic()-start)


def motion_fit(d, model, folds, seed, out, route_training=()):
    v = probe.velocities()
    features, samples = collect(d, model, v, route_training, seed)
    heads, pred, meta, params = fit_heads(d, features, folds, v)
    probe.write_json(out/'heads.json', params)
    probe.write_csv(out/'velocity.csv', probe.score(meta, {'triple':pred}, seed))
    np.savez_compressed(out/'velocity.npz', xy_mps=pred,
                        track=np.array([r['track_id'] for r in meta]),
                        frame=np.array([r['frame'] for r in meta]),
                        count=np.array([r['pillars'] for r in meta]))
    return heads, samples, v


def run(seed, out):
    start = time.monotonic()
    initialize(seed)
    d = load_data()
    model, fixed, hashes = frozen(d, seed)
    out.mkdir(parents=True, exist_ok=False)
    for path in [probe.CACHE, Path(__file__), Path(probe.__file__), Path(tp.__file__), Path(bench.__file__)]:
        hashes[str(path)] = probe.digest(path)
    probe.write_json(out/'protocol.json', dict(seed=seed, hashes=hashes, outer=FOLDS, student=probe.MODEL,
                     train=d.ids, roles='Two test scenes for the motion fit. All six seen by student and routes.',
                     modes=list(MODES), steps=[1], device='cpu', threads=1, argv=sys.argv))
    heads, _, v = motion_fit(d, model, FOLDS, seed, out)
    stats = evaluate(d, model, fixed, heads, v, out)
    stats['total_seconds'] = time.monotonic()-start
    probe.write_json(out/'checks.json', stats)
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.out)
