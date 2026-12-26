"""At 2 s on the winner host, separate both gate factors from semantic decisions.

The first letter selects the gate route weights, the second its bias and the
third the whole semantic head. All 8 corners share observations and queries.
The original two corners must reproduce the main audit at every anchor.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import csv
import gzip
from itertools import permutations, product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import paths_v155 as paths
from tools.eval import summarize_paths_v155 as report

base = paths.base
DESIGN = tuple(''.join(x) for x in product('ow', repeat=3))
KEYS = ('routes', 'bias', 'semantic')


def factorial(heads):
    source = {'o': heads['open'], 'w': heads['winner']}
    out = {}
    for name in DESIGN:
        route, bias, semantic = name
        head = deepcopy(source[semantic])
        head.occupancy.routes = deepcopy(source[route].occupancy.routes)
        head.occupancy.bias = deepcopy(source[bias].occupancy.bias)
        out[name] = head.eval()
    return out


def evaluate(fp, trials, pair, table, selected):
    out = {key: [] for key in DESIGN}
    for v in torch.from_numpy(selected).split(16384):
        votes = fp.query(pair, table, v)
        semantics = {s: trials['oo'+s](votes, 4)[:, :17].argmax(-1) for s in 'ow'}
        free = {g: trials[g+'o'].occupancy(votes, 4).argmax(-1) == 17
                for g in ('oo', 'ow', 'wo', 'ww')}
        for name in DESIGN:
            pred = semantics[name[-1]].masked_fill(free[name[:2]], 17)
            out[name].append(pred.byte().numpy())
    return {key: np.concatenate(arrays) for key, arrays in out.items()}


def effects(values):
    if set(values) != set(DESIGN):
        raise ValueError('Incomplete factorial')
    delta = values['www']-values['ooo']
    totals = np.zeros(3)
    for order in permutations(range(3)):
        active = list('ooo')
        for index in order:
            previous = values[''.join(active)]
            active[index] = 'w'
            totals[index] += values[''.join(active)]-previous
    totals /= 6
    if not np.isclose(totals.sum(), delta, atol=1e-10, rtol=0):
        raise ValueError('Factor effects do not sum to the diagonal change')
    return dict(**values, delta=delta, **dict(zip(KEYS, totals)))


def guard(start, seconds):
    if time.monotonic()-start > seconds-6:
        raise TimeoutError('Time limit, do not publish incomplete seed')
    if base.memory_mib() > 1950:
        raise MemoryError('Approaching 2 GB memory budget')


def scene_run(ar, model, trials, seq, scene, entries, files, strata, cm, totals, start, seconds):
    # j=1 supplies history for the first legal forecast. The last four frames
    # are targets only. Each posterior is a nonrecursive single-frame result.
    prev = None
    for j in range(1, len(seq)-4):
        guard(start, seconds)
        i = seq[j]
        row = base.window(i, entries, files)
        if not bool(row['image_valid'][0]) or bool(row['gaps'][0] > 0) != (j >= 2):
            raise ValueError('Wrong scene history')
        feat = model.encoder(ar.adapter.normalize_views(row['rgb'][None, -1], 'cpu'))
        points = ar.adapter.frustum(row['s2e'][None, -1], row['K'][None, -1], 'cpu')
        now = model.spatial.forward_frame(feat, None, points)[0][0]
        now = now.float().softmax(-1).half().contiguous()
        del feat, points
        if j == 1:
            prev = now
            continue
        motion = ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(), row['gaps'].numpy(), 'acceleration')
        table = ar.fp.indices(motion, 4, 200, 200, 'cpu')
        t = seq[j+4]
        _, gt, visible = base.load_targets(files, [i, t], strata.labels, strata.masks)[1]
        valid = np.flatnonzero(visible & (gt < 18))
        pred = evaluate(ar.fp, trials, (prev, now), table, valid)
        ref = gt[valid].astype(np.int32)*18
        for key, x in pred.items():
            cm[scene, i, t, key] = np.bincount(ref+x, minlength=324).reshape(18, 18)
        for _, c, status, region, ids in strata.subsets(i, t):
            if status != 'moving':
                continue
            where = np.searchsorted(valid, ids)
            if not np.array_equal(valid[where], ids):
                raise ValueError('Wrong target visibility')
            for key, x in pred.items():
                chosen = x[where]
                hit = int((chosen == c).sum())
                totals[scene, key, c, region] += [1, len(chosen), hit, int((chosen != 17).sum()),
                                                  100*hit/len(chosen)]
        prev = now
        strata.labels.pop(i)
        strata.masks.pop(i)
        if j % 3 == 0:
            base.release_memory()
        if j % 10 == 0:
            print(scene, j, 'elapsed', round(time.monotonic()-start, 2),
                  'peak MiB', round(base.memory_mib(), 1), flush=True)
    strata.labels.clear()
    strata.masks.clear()
    strata.cache.clear()


def check(path, cm, totals, sha):
    if sha != json.loads((path/'run.json').read_text())['sha256']:
        raise ValueError('Wrong host or donor weights')
    compared = 0
    with gzip.open(path/'counts.csv.gz', 'rt', newline='') as f:
        lines = csv.reader(f)
        next(lines)
        for scene, i, t, head, step, *row in lines:
            if step != '4':
                continue
            key = (scene, int(i), int(t), head[0]*3)
            if not np.array_equal(cm[key].ravel(), np.asarray(row, np.int64)):
                raise ValueError('Replay mismatch '+str(key))
            compared += 1
    if compared != 276 or len(cm) != 138*8:
        raise ValueError('Incomplete paired replay')
    seen = set()
    with (path/'motion.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['step'] != '4':
                continue
            key = (r['scene'], r['readout'][0]*3, int(r['class']), r['subset'])
            values = [int(r[k]) for k in ('boxes', 'voxels', 'same_class', 'nonfree')]
            if key not in totals or not np.array_equal(totals[key][:4], values):
                raise ValueError('Motion count mismatch '+str(key))
            seen.add(key)
    if len(seen)*4 != len(totals):
        raise ValueError('Incomplete motion groups')
    return compared, len(seen)


def rows(cm, totals):
    for scope, keep in report.scopes():
        scenes = [report.reference.SCENES[i] for i in keep]
        pooled = {name: report.metrics(sum(x for (s, _, _, h), x in cm.items()
                                           if h == name and s in scenes)) for name in DESIGN}
        for metric in pooled['ooo']:
            values = {name: pooled[name][metric] for name in DESIGN}
            yield dict(scope=scope, class_id='', subset='full', metric=metric, voxels='',
                       **effects(values))
        for c, region in product((4, 7), ('target', 'entered', 'vacated')):
            pooled = {h: sum((totals.get((s, h, c, region), np.zeros(5)) for s in scenes),
                             np.zeros(5)) for h in DESIGN}
            boxes, n = pooled['ooo'][:2]
            if not all(np.array_equal(x[:2], [boxes, n]) for x in pooled.values()):
                raise ValueError('Changing support')
            if not n:
                continue
            for name, col, scale in [('same_class', 2, 100/n), ('nonfree', 3, 100/n),
                                     ('box_avg_same', 4, 1/boxes)]:
                values = {h: x[col]*scale for h, x in pooled.items()}
                if col == 3 and any(values[g+'o'] != values[g+'w'] for g in ('oo', 'ow', 'wo', 'ww')):
                    raise ValueError('Semantic branch changed the binary mask')
                yield dict(scope=scope, class_id=c, subset=region, metric=name, voxels=int(n),
                           **effects(values))


def parameters(heads):
    result = {}
    for name, head in heads.items():
        gate = head.occupancy
        bias = gate.bias-gate.bias[17]
        result[name] = dict(gate_routes_2s=gate.routes[4].softmax(0).tolist(),
                            gate_bias_relative_free=bias.tolist(),
                            gate_threshold=(-bias).exp().tolist())
    return result


@torch.inference_mode()
def run(seed, root, out, seconds):
    from tools.eval import rgb_archive as ar
    from tools.eval.audit_path_motion import Strata
    start = time.monotonic()
    path = root/f'v155_winner_{seed}'
    pack, groups, ids, files, entries = base.load_split()
    strata = Strata(pack, ids, {}, {})
    model, heads, sha, _ = paths.student(ar, 'winner', seed)
    trials = factorial(heads)
    cm = {}
    totals = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    for group in groups:
        for seq in group:
            scene_run(ar, model, trials, seq, pack['scenes'][seq[0]], entries, files, strata,
                      cm, totals, start, seconds)
    matched, groups_checked = check(path, cm, totals, sha)
    summary = list(rows(cm, totals))
    guard(start, seconds)
    out.mkdir(parents=True, exist_ok=False)
    with gzip.open(out/'counts.csv.gz', 'xt', compresslevel=3, newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['scene', 'anchor', 'target', 'trial']+report.reference.LABELS)
        for key, values in sorted(cm.items()):
            w.writerow([*key, *values.ravel()])
    with (out/'motion.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['scene', 'trial', 'class', 'subset', 'boxes', 'voxels', 'same_class',
                    'nonfree', 'box_avg_same_class_pct'])
        for key, v in sorted(totals.items()):
            w.writerow([*key, *map(int, v[:4]), v[4]/v[0]])
    report.reference.save(out/'effects.csv', summary)
    meta = dict(host='winner', seed=seed, sha256=sha, compared_matrices=matched,
                compared_motion_groups=groups_checked, seconds=time.monotonic()-start,
                peak_mib=base.memory_mib(), num_threads=torch.get_num_threads(),
                parameters=parameters(heads))
    print(meta, flush=True)
    (out/'run.json').write_text(json.dumps(meta, indent=2)+'\n')


def combine(root, out):
    rows_by_seed = []
    ident = ('scope', 'class_id', 'subset', 'metric', 'voxels')
    for z in (0, 1):
        path = root/f'v155_components_{z}'
        if json.loads((path/'run.json').read_text())['seed'] != z:
            raise ValueError('Wrong seed')
        with (path/'effects.csv').open(newline='') as f:
            rows_by_seed.append(list(csv.DictReader(f)))
    if len(rows_by_seed[0]) != len(rows_by_seed[1]):
        raise ValueError('Mismatched lengths')
    mean = []
    for first, second in zip(*rows_by_seed):
        if any(first[name] != second[name] for name in ident):
            raise ValueError('Unmatched regions')
        values = {key: (float(first[key])+float(second[key]))/2 for key in DESIGN}
        mean.append({**{key: first[key] for key in ident}, **effects(values)})
    report.reference.save(out, mean)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=360)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--seed', type=int, choices=(0, 1))
    choice.add_argument('--combine', action='store_true')
    args = parser.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CPU only')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.combine:
        combine(args.root, args.out)
    else:
        run(args.seed, args.root, args.out, args.max_seconds)
