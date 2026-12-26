"""Exploratory temporal controls for *new* admissions under CI_upper.

Fixed inequalities only. No labels, poses after the current frame, motion
flags, object boxes or fitted thresholds participate in these decisions.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import components_v134 as core
from tools.eval import forecast_paths as fp
from tools.eval import motion_v134 as motion


BASE = Path('experiment_reports/v134_motion')
RULES = ('rise', 'fall', 'vs_history', 'vs_local', 'previous_class',
         'both_local', 'all_labels', 'gate_winner', 'block_movable')
METHODS = motion.METHODS[:5] + RULES


def vetoes(votes, semantic, gate):
    """Only called for future sites opened by the high bias but not CI."""
    a, b, u, v = votes
    rows = torch.arange(len(a), device=a.device)
    groups = torch.as_tensor(core.paired.GROUPS, device=a.device)
    mobile = groups[semantic] != 0
    valid_a, valid_b, valid_u, valid_v = [x.amax(1) > 0 for x in votes]
    valid = valid_a & valid_b & valid_u
    x, y, z = a[rows, semantic], b[rows, semantic], u[rows, semantic]
    rise = valid & (x > y) & (x > z)
    g = a[rows, gate]
    return dict(
        rise=mobile & rise,
        fall=mobile & valid & (x < y) & (x > z),
        vs_history=mobile & valid_a & valid_b & (x > y),
        vs_local=mobile & valid_a & valid_u & (x > z),
        previous_class=mobile & valid & (x > z) & (b.argmax(1) != semantic),
        both_local=mobile & rise & valid_v & (x > v[rows, semantic]),
        all_labels=rise,
        gate_winner=(groups[gate] != 0) & valid & (g > b[rows, gate]) & (g > u[rows, gate]),
        block_movable=mobile)


def predict(query, k, params, *, panel=False, all_labels=False):
    """Deploy rise or its all-label control with one gate mixture and one flux."""
    routes, bias, mag, sign = params
    votes = core.normalize(query)
    w, l = core.mix(votes, routes['GC'], 'both')
    mix = w+l
    gated = core.prediction(mix*bias['GC'], False) != 17
    high = core.prediction(mix*bias['high'], False)
    opened = high != 17
    delta = core.changes(votes)

    def label(key):
        branches = core.mix(votes, routes[key], 'both')
        z = [mag[key][j]*x.abs() + sign[key][j]*x for j, x in enumerate(delta)]
        score = (branches[0]*z[0].exp() + branches[1]*z[1].exp())*bias[key]
        return core.prediction(score, True)

    si = label('SI')
    upper = si.masked_fill(~opened, 17)
    if k == 0 and not panel:
        return upper
    ids = (opened & ~gated).nonzero().flatten() if k else si[:0]
    if not panel:
        a, b, u = votes[:3]
        c = si[ids]
        valid = (b[ids].amax(1) > 0) & (u[ids].amax(1) > 0)
        veto = valid & (a[ids, c] > b[ids, c]) & (a[ids, c] > u[ids, c])
        if not all_labels:
            veto &= torch.as_tensor(core.paired.GROUPS, device=a.device)[c] != 0
        upper[ids[veto]] = 17
        return upper
    veto = vetoes([x[ids] for x in votes], si[ids], high[ids])

    def remove(name):
        prediction = upper.clone()
        prediction[ids[veto[name]]] = 17
        return prediction

    a, b = core.mix(votes, routes['GI'], 'both')
    initial = core.prediction((a+b)*bias['GI'], False) != 17
    original = [si.masked_fill(~initial, 17), si.masked_fill(~gated, 17),
                label('SC').masked_fill(~gated, 17), upper, si.masked_fill(~(initial | gated), 17)]
    return torch.stack(original + [remove(name) for name in RULES]).numpy().astype(np.uint8)


def validate(data, baseline):
    for key in ('index', 'tracks', 'recovery'):
        np.testing.assert_array_equal(data[key], baseline[key])
    np.testing.assert_array_equal(data['hits'][:, :5], baseline['hits'][:, :5])
    np.testing.assert_array_equal(data['cm'][:5], baseline['cm'][:5])
    changed = data['cm'][5:]
    if (not np.all(changed[:, :, 0] == data['cm'][3, :, 0])
            or not np.all(changed.sum(-1) == data['cm'][3].sum(-1))
            or np.any(changed[..., :17] > data['cm'][3, ..., :17])):
        raise AssertionError('An exploratory rule changed current observations or added decisions')


def run(out, base=BASE):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = fp.tr.bench.input_cache(core.cpu.RGB, mmap=True)
    train, _ = fp.tr.bench.scene_split(pack['scenes'], 5)
    names, anchors = fp.tr.fc.chronology(pack, train)
    if 'segs' in pack or len(anchors) != 206 or sorted(set(names)) != list(core.TRAIN):
        raise ValueError('Expected RGB-only training fold')
    sites, digest = core.cpu.choose_sites(pack, train, 1)
    primary = json.loads((base/'metadata.json').read_text())
    if digest != primary['site_digest'] or tuple(primary['methods'][:5]) != METHODS[:5]:
        raise ValueError('Mismatched motion controls')
    strata, times = motion.build_strata(pack, train, sites), fp.frame_times(pack)
    out.mkdir(parents=True)
    records = []
    for old in primary['records']:
        start = time.monotonic()
        seed = old['seed']
        ckpt, info, heads, hashes = core.paired.load_pair(seed, pack, fp)
        path = base/old['file']
        if (hashes != old['routes'] or old['checkpoint'] != info['sha256']
                or core.paired.digest(path) != old['archive']):
            raise ValueError('Source weights, routes or archive changed')
        model = fp.tr.bench.RealV7BenchModel(info['model'], pack['depth_w'], pack['depth_b']).eval()
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        with torch.inference_mode():
            params = [core.parameters(heads, k) for k in range(5)]
            batches = core.query_batches(model, train, set(anchors), pack, sites, times,
                                         fp, with_addresses=True)
            print('Training-only temporal controls, seed', seed, flush=True)
            data = motion.collect(batches, lambda x, k: predict(x, k, params[k], panel=True),
                                  strata, sites, methods=METHODS)
            with np.load(path, allow_pickle=False) as baseline:
                validate(data, baseline)
        file = out/f'history_{seed}.npz'
        np.savez_compressed(file, **data)
        record = dict(seed=seed, file=file.name, archive=core.paired.digest(file), source=old['archive'],
                      seconds=time.monotonic()-start)
        records.append(record)
        print('Verified seed', seed, round(record['seconds'], 1), flush=True)
    meta = dict(primary, methods=METHODS, records=records)
    (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


def score_rows(cm):
    totals = cm.sum(1)
    steps = core.ref.iou(totals)
    scores = core.ref.endpoints(steps)
    stats = core.paired.label_sets(scores)
    # The veto can only turn an existing nonfree decision into free.
    for i, name in enumerate(METHODS):
        row = dict(method=name, **core.ref.describe(stats['macro17'][i], 'miou_'),
                   **core.ref.describe(stats['macro17'][i]-stats['macro17'][1], 'vs_CI_'),
                   **core.ref.describe(stats['macro17'][i]-stats['macro17'][3], 'vs_upper_'))
        for group in ('geometry', 'movable', 'pedestrian', 'car', 'truck', 'ground'):
            row[group+'_4d'] = stats[group][i, 1]
            row['d_'+group+'_4d'] = stats[group][i, 1]-stats[group][3, 1]
        row.update({f'f{k}': steps[i, k, :17].mean() for k in range(1, 5)})
        yield row


def withdrawals(cm):
    values = cm.sum(1)
    base = values[3]
    for i, method in enumerate(METHODS[5:], start=5):
        diff = base - values[i]
        for step in range(1, 5):
            delta = diff[step, :, :17]
            for c, label in enumerate((*core.ref.NAMES, 'all')):
                count = delta[:, c].sum() if c < 17 else delta.sum()
                tp = delta[c, c] if c < 17 else delta.diagonal().sum()
                empty = delta[17, c] if c < 17 else delta[17].sum()
                yield dict(method=method, seconds=step*.5, label=label, removed=count,
                           lost_same_class=tp, removed_true_free=empty, other_occupied=count-tp-empty)


def summarize(out, root):
    meta = json.loads((root/'metadata.json').read_text())
    if tuple(meta['methods']) != METHODS:
        raise ValueError('Changed method ordering')
    tables = []
    for rec in meta['records']:
        file = root/rec['file']
        if core.paired.digest(file) != rec['archive']:
            raise ValueError('Archive hash changed')
        with np.load(file, allow_pickle=False) as raw:
            data = dict(raw)
        rows = motion.motion_rows(data, methods=METHODS)
        tables.append((rec['seed'], dict(summary=list(score_rows(data['cm'])), motion=rows['motion'],
                      by_scene=rows['by_scene'], class_counts=rows['class_counts'],
                      withdrawals=list(withdrawals(data['cm'])),
                      without_scene=[dict(removed=scene, **row) for s, scene in enumerate(core.TRAIN)
                                     for row in score_rows(np.delete(data['cm'], s, axis=1))])))
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    for name in tables[0][1]:
        groups = [r[name] for _, r in tables]
        if len(set(map(len, groups))) != 1:
            raise ValueError('Mismatched seed support')
        rows = [dict(seed=seed, **r) for seed, table in tables for r in table[name]]
        for group in zip(*groups):
            mean = dict(seed='mean')
            for k, value in group[0].items():
                if isinstance(value, str) or k in ('seconds', 'boxes', 'tracks', 'voxels', 'gt'):
                    if any(r[k] != value for r in group):
                        raise ValueError('Mismatched paired rows')
                    mean[k] = value
                else:
                    mean[k] = np.mean([r[k] for r in group])
            rows.append(mean)
        core.ref.save(out/f'{name}.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--base', type=Path, default=BASE)
    cli.add_argument('--report-from', type=Path)
    cli.add_argument('--extract-only', action='store_true')
    args = cli.parse_args()
    if args.report_from is None:
        run(args.out, args.base)
    if not args.extract_only:
        summarize(args.out, args.report_from or args.out)
