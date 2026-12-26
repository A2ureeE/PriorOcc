"""Paired replay of original and refitted v13.0 A students at all five time offsets."""
import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_flat_v153 as fit

s, m, b, probe = fit.s, fit.m, fit.b, fit.probe
fp, tp = s.fp, m.tp
# Keep data and temporal weights of both test-time interventions unchanged.
ARMS = ('joint', 'joint_test_flat', 'flat', 'flat_test_joint')
TIERS = ('raw_half', 'current', 'half', 'one', 'one_half', 'two')
CLASSES = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle',
           'pedestrian', 'cone', 'trailer', 'truck', 'driveable', 'other_flat',
           'sidewalk', 'terrain', 'manmade', 'vegetation')


def load_json(path):
    return json.loads(path.read_text())


def read_student(d, folder, protocol):
    model = b.RealV7BenchModel(probe.MODEL, d.pack['depth_w'], d.pack['depth_b'])
    restored = s.restore_student(model, protocol, folder)
    if not restored.student or restored.requires_prior:
        raise ValueError('Unexpected inference prior')
    return restored


@torch.no_grad()
def collect_routes(d, model, protocol):
    """Use the v13.0 sampling routine but skip the unrelated velocity-model fit."""
    rng = np.random.default_rng(protocol['seed'])
    samples = [[] for _ in range(5)]
    training = set(protocol['train_scenes'])
    anchors = []
    for obs in m.observe(d, model, training):
        if obs.j in d.anchors:
            m.sample_paths(d, obs, training, rng, samples)
            anchors.append(obs.i)
        fit.max_memory()
    if anchors != protocol['train_anchors']:
        raise ValueError('Route sample order changed')
    total = len(anchors)*protocol['route_samples']
    for k in range(5):
        a, y = zip(*samples[k])
        samples[k] = torch.cat(a), torch.cat(y)
        del a, y
        if len(samples[k][0]) != total:
            raise ValueError('Unexpected training volume')
        fit.max_memory()
    return samples


def fit_heads(d, model, recipe, out, name):
    begin = time.monotonic()
    samples = collect_routes(d, model, recipe)
    fixed, params = s.fit_paths(samples, recipe['seed'])
    probe.write_json(out/(name+'_routes.json'), params)
    print('fitted', name, round(time.monotonic()-begin, 2), fit.max_memory(), flush=True)
    return fixed, params


def scores(hist):
    tp_count = hist.diagonal()[:-1]
    rows, cols = hist.sum(1)[:-1], hist.sum(0)[:-1]
    iou = 100.*tp_count/np.maximum(1, rows+cols-tp_count)
    result = tp.metric(hist)
    result.update(no_truck=float(np.delete(iou, 10).mean()), no_bus=float(np.delete(iou, 3).mean()),
                  dynamic=float(iou[[2, 3, 4, 5, 6, 7, 9, 10]].mean()))
    result.update(zip(CLASSES, iou))
    return result


def summarize(hist, rows, names):
    """Average per-time scores, always pooling counts before IoU within a time."""
    scenes = np.array([r['scene'] for r in rows])
    tiers = np.array([r['tier'] for r in rows])
    if (hist.shape != (len(names), len(rows), 18, 18) or (hist < 0).any()
            or not (hist.sum(3) == hist[0].sum(2)[None]).all()):
        raise ValueError('Arms did not score identical target sites')
    for i, name in enumerate(names):
        for scene in ['all', *sorted(set(scenes))]:
            future = []
            selected = np.ones(len(rows), bool) if scene == 'all' else scenes == scene
            for tier in TIERS:
                ids = selected & (tiers == tier)
                if not ids.any():
                    raise ValueError('Incomplete time support')
                counts = hist[i, ids].sum(0)
                values = scores(counts)
                if tier in TIERS[2:]:
                    future.append(values)
                yield dict(model=name, scene=scene, horizon=tier, frames=int(ids.sum()), **values)
            if any((selected & (tiers == k)).sum() != ids.sum() for k in TIERS[2:]):
                raise ValueError('Different future anchor counts')
            means = {k: float(np.mean([r[k] for r in future])) for k in future[0]}
            yield dict(model=name, scene=scene, horizon='future', frames=int(ids.sum()), **means)


def compare_original(rows, hist, reference):
    """Require exact 0.5 s parity with the historical CPU baseline, not rounded mIoU."""
    take = [j for j, r in enumerate(rows) if r['tier'] == 'half']
    with (reference/'frames.csv').open() as f:
        saved = list(csv.DictReader(f))
    keys = ('scene', 'anchor', 'target')
    if [[str(rows[i][k]) for k in keys] for i in take] != [[r[k] for k in keys] for r in saved]:
        raise ValueError('Historical anchor mismatch')
    with np.load(reference/'counts.npz', allow_pickle=False) as ref:
        if tp.MODES[0] != 'fixed_flux' or not np.array_equal(hist[take], ref['hist'][:, 0]):
            raise ValueError('Historical fixed_flux mismatch')
    return len(saved)


def validate_targets(d, obs):
    """No pre-scene history and no look-ahead for the pose prediction."""
    if obs.old is None:
        if obs.j and d.pack['scenes'][d.ids[obs.j-1]] == obs.scene:
            raise ValueError('History disappeared within a scene')
        return torch.zeros_like(obs.raw), np.eye(4)
    if d.pack['scenes'][d.ids[obs.j-1]] != obs.scene:
        raise ValueError('Carried history across scene boundary')
    if obs.j not in d.anchors:
        return obs.old, obs.delta.numpy()
    if (obs.odom is None or d.ids[obs.j-2:obs.j+5] != list(range(obs.i-2, obs.i+5))
            or set(d.pack['scenes'][obs.i-2:obs.i+5]) != {obs.scene}):
        raise ValueError('Invalid motion window')
    return obs.old, obs.odom


@torch.inference_mode()
def replay(d, model, fixed, recipe, mode):
    model.live_transform = fit.flat if mode in ('flat', 'joint_test_flat') else None
    test = set(recipe['test_scenes'])
    frames, cm, inspected, mismatch = [], [], 0, 0
    begin = time.monotonic()
    for obs in m.observe(d, model, test):
        old, odom = validate_targets(d, obs)
        state = tp.normalized(old), tp.normalized(obs.raw)
        for k in range(5 if obs.j in d.anchors else 1):
            target = obs.i+k
            # The fixed head is pointwise. Query only sites scored by the common metric.
            table = fp.indices(odom, k, 200, 200, 'cpu')
            labels = d.strata.labels[target].flatten()
            valid = (d.strata.masks[target].flatten() & (labels < 18)).nonzero().flatten()
            truth = labels[valid].numpy()
            def append(tier, pred):
                frames.append(dict(scene=obs.scene, anchor=obs.i, target=target, tier=tier,
                                   visible=len(valid)))
                cm.append(tp.confusion(truth, pred[None].numpy())[0])
            if k == 0:
                append('raw_half', obs.raw.view(-1, 18)[valid].argmax(-1))
            pred = torch.cat([tp.predict(state, table, ids, fixed, k, {})[0]
                              for ids in valid.split(16384)])
            check = fixed.decide(fp.query((old, obs.raw), table, valid[::257]), k)
            inspected += len(check)
            mismatch += int((check != pred[::257]).sum())
            append(TIERS[k+1], pred)
        del state
        fit.max_memory()
    current = [r['anchor'] for r in frames if r['tier'] == 'current']
    anchors = [r['anchor'] for r in frames if r['tier'] == 'half']
    if (current != [i for i in d.ids if d.pack['scenes'][i] in test] or
            anchors != [d.ids[j] for j in sorted(d.anchors) if d.pack['scenes'][d.ids[j]] in test]):
        raise ValueError('Wrong target list')
    stats = dict(mode=mode, frames=len(current), anchors=len(anchors), sites=inspected,
                 mismatch=mismatch, seconds=time.monotonic()-begin, peak_rss_bytes=fit.max_memory())
    print(stats, flush=True)
    return frames, np.stack(cm), stats


def run(folder, out, verify_paths=False):
    if out.exists():
        raise FileExistsError(out)
    start, tick = fit.now(), time.monotonic()
    torch.set_num_interop_threads(1)
    protocol = load_json(folder/'student.json')['protocol']
    recipe = protocol['original']
    original = Path(protocol['reference'])
    seed = recipe['seed']
    m.initialize(seed)
    for file, digest in protocol['hashes'].items():
        if digest != probe.digest(file):
            raise ValueError(f'Changed input {file}')
    old = load_json(original/'student.json')['protocol']
    fit.verify.changes(old, recipe)
    d = m.load_data()
    diff = fit.verify.changes(recipe, s.protocol_for(d, recipe['fold'], seed))
    base = read_student(d, original, old)
    fitted = read_student(d, folder, protocol)
    fitted.live_transform = fit.flat
    audit = load_json(folder/'audit.json')
    if (fit.fingerprint(fitted) != audit['final_state'] or not all(audit['matched'].values())
            or protocol['init_sha256'] != audit['initial_state']):
        raise ValueError('Unmatched training record')
    if set(recipe['train_scenes']) & set(recipe['test_scenes']):
        raise ValueError('Overlapping supervised and test scenes')
    out.mkdir(parents=True)
    original_params = load_json(original/'routes.json')
    baseline = fp.PathHead.restore('fixed_flux', original_params).eval()
    if verify_paths:
        _, replayed = fit_heads(d, base, recipe, out, 'original')
        if replayed != original_params:
            raise ValueError('Original route calibration changed')
        gc.collect()
    flat_head, _ = fit_heads(d, fitted, recipe, out, 'flat')
    gc.collect()
    rows, counts, records = None, [], []
    for mode in ARMS:
        model, head = (base, baseline) if mode.startswith('joint') else (fitted, flat_head)
        current, cm, record = replay(d, model, head, recipe, mode)
        if rows is not None and current != rows:
            raise ValueError('Mode-specific target support')
        if mode == 'joint':
            parity = compare_original(current, cm, original)
        rows = current
        records.append(record)
        counts.append(cm)
        probe.write_csv(out/(mode+'.csv'), summarize(cm[None], rows, [mode]))
    counts = np.stack(counts)
    probe.write_csv(out/'frames.csv', rows)
    probe.write_csv(out/'metrics.csv', summarize(counts, rows, ARMS))
    np.savez_compressed(out/'counts.npz', names=ARMS, hist=counts)
    files = [Path(__file__), folder/'student.json', folder/'student.pth', folder/'audit.json',
             original/'counts.npz', original/'frames.csv', Path(tp.__file__), Path(fp.__file__),
             Path(fp.ego_motion.__file__), Path(b.__file__)]
    details = dict(seed=seed, fold=recipe['fold'], started=start, ended=fit.now(), argv=sys.argv,
                   elapsed_s=time.monotonic()-tick, max_rss_bytes=fit.max_memory(),
                   cpu_threads=torch.get_num_threads(), changed_python_sources=diff,
                   checked_original_0p5=parity, original_path_refit_exact=True if verify_paths else None,
                   training=str(folder), reference=str(original), records=records,
                   sha256={str(p): probe.digest(p) for p in files},
                   outputs={p.name: probe.digest(p) for p in sorted(out.iterdir())})
    probe.write_json(out/'summary.json', details)
    print('completed', seed, round(details['elapsed_s'], 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify-paths', action='store_true')
    args = parser.parse_args()
    run(args.fit, args.out, args.verify_paths)
