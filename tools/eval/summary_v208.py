"""Independently reduce paired counters, equal-weighting seeds and forecast times."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('experiment_reports/v208')
MODES = ('clean', 'marginal', 'pairing', 'both', 'ray', 'self', 'physical', 'lidar')
KINDS = ('joint', 'clean_gate', 'clean_class', 'gt_gate')
SCENES = ('scene-0061', 'scene-0655', 'scene-0757')
DYNAMIC = [2, 3, 4, 5, 6, 7, 9, 10]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    if not data:
        raise ValueError('Missing rows for '+str(path))
    def save(file):
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in data for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    if path.suffix == '.gz':
        with gzip.GzipFile(filename=str(path), mode='xb', mtime=0) as compressed:
            with io.TextIOWrapper(compressed, newline='') as text:
                save(text)
    else:
        with path.open('x', newline='') as file:
            save(file)


def originals(fold, seed):
    file = Path('experiment_reports/v164')/f'{fold}_{seed}_reflect.npz'
    meta = json.loads(file.with_suffix('.json').read_text())
    require(meta['counts'] == digest(file), 'Wrong external counts')
    with np.load(file, allow_pickle=False) as d:
        return {(i, k): m for (i, j, k), m in zip(d['index'], d['counts']) if i+k == j}


def check_support(panel):
    support = {0: defaultdict(int), 1: defaultdict(int)}
    for obs in panel['rows']:
        for key in ('first_kept', 'first_count', 'pairs_kept', 'known_sites', 'nonempty'):
            support[obs['seed']][key] += obs[key]
    targets = dict(first='first_kept', depth='first_count', pairs='pairs_kept',
                   occupied='known_sites', site='nonempty')
    for item in panel['features']:
        if item['group'] != 'all' or item['task'] not in targets:
            continue
        values = support[item['seed']]
        require(item['n'] == values[targets[item['task']]], 'Wrong score denominator')
        if item['task'] == 'depth':
            require(item['retained'] == values['first_kept'], 'Missing surface')
        if 'brier' in item:
            require(-1.e-9 <= item['brier'] <= 2.000001*item['n'], 'Impossible Brier sum')


def collect(root, pilot):
    initial = json.loads((root/'protocol.json').read_text())
    meta = json.loads((root/'manifest.json').read_text())
    require(not initial['smoke'] and not meta['smoke'] and meta['device'] == 'cpu'
            and meta['threads'] == 1 and meta['history'] == 'original clean student'
            and meta['external_order'] == ['public', 'lidar']
            and not (meta['sample'] and not pilot), 'Wrong observation protocol')
    for key in ('teacher', 'files', 'images', 'split', 'smoke', 'sample'):
        require(initial[key] == meta[key], 'Different source '+key)
    for name, value in meta['outputs'].items():
        require(digest(root/name) == value, 'Changed output '+name)
    reports = json.loads(Path('experiment_reports/v184/reflect/manifest.json').read_text())['cache']
    observed = {r['index']: r for r in reports['frames']}
    all_logs = {}
    with Path('experiment_reports/v167_inventory/splits.csv').open() as f:
        for row in csv.DictReader(f):
            if row['fold'] != 'dev':
                all_logs[row['scene']] = row['driving_log']
    files = []
    records, matrix, teachers, scenes, rows, common = [], [], [], [], [], {}
    identifiers = set()
    for scene in SCENES:
        parts = ('pilot',) if pilot else ('pilot', 'remaining')
        fold = 'B' if scene == SCENES[-1] else 'A'
        cfg = initial['split'][fold]
        require(scene in cfg['test'] and all_logs[scene] not in {all_logs[s] for s in cfg['train']},
                'Contaminated local student')
        ids = sorted(i for i, r in observed.items() if r['scene'] == scene)
        first = [ids[len(ids)*n//8] for n in (1, 3, 5, 7)]
        baseline = [originals(fold, s) for s in range(2)]
        for z in range(2):
            require(initial['student'][f'{fold}_{z}'] == meta['seeds'][fold][z]['model'],
                    'Changed held-log student')
        for part in parts:
            source = root/(scene+'_'+part+'.json')
            panel = json.loads(source.read_text())
            expected = first if part == 'pilot' else [i for i in ids if i not in first]
            require(panel['scene'] == scene and panel['ids'] == expected and panel['fold'] == fold
                    and panel['log'] == all_logs[scene] and not identifiers.intersection(expected)
                    and panel['counts'] == digest(source.with_suffix('.npz')), 'Unpaired shard or mask')
            identifiers.update(expected)
            check_support(panel)
            with np.load(source.with_suffix('.npz'), allow_pickle=False) as archive:
                m, t = archive['counts'], archive['current']
                require(archive['records'].tolist() == expected and tuple(archive['modes']) == MODES
                        and tuple(archive['decisions']) == KINDS, 'Changed grouping')
            n = len(expected)
            require(m.shape == (n, 2, 8, 5, 4, 18, 18) and t.shape == (n, 2, 18, 18)
                    and m.dtype == t.dtype == np.int32 and m.min() >= 0 and t.min() >= 0
                    and (m.sum(-1) == m[:, :1, :1, :, :1].sum(-1)).all()
                    and (t.sum(-1) == m[:, 0, 0, 0, 0].sum(-1)[:, None]).all(),
                    'Confusion shape or support changed')
            # Gate-only and class-only substitutions must preserve complementary events.
            require((m[..., 1, :, 17] == m[:, :, :1, :, 0, :, 17]).all()
                    and (m[..., 2, :, 17] == m[..., 0, :, 17]).all()
                    and not m[..., 3, :17, 17].any() and not m[..., 3, 17, :17].any(),
                    'Unexpected geometry changes')
            for r, (j, z) in zip(panel['rows'], np.ndindex(n, 2)):
                i = expected[j]
                orig = np.stack([baseline[z][i, k] for k in range(5)])
                delta = (np.abs(m[j, z, 0, :, 0]-orig).sum((-1, -2))//2).tolist()
                require(r['seed'] == z and r['index'] == i and r['token'] == observed[i]['token']
                        and r['truth_digest'] == observed[i]['labels'] and r['vs_gpu_l1_half'] == delta
                        and (orig.sum(-1) == m[j, z, 0, :, 0].sum(-1)).all(),
                        'Mismatched stored student or visibility')
                rows.append(r)
            require(len(panel['rows']) == 2*n, 'Missing seed')
            records.extend(dict(scene=scene, **item) for item in panel['features'])
            matrix.append(m)
            teachers.append(t)
            scenes.extend([scene]*n)
            files.append(source.name)
    require(len(identifiers) == (12 if pilot else 103) and len(rows) == 2*len(identifiers),
            'Incomplete held logs')
    summary = dict(n=len(identifiers), shards=files, max_marginal_error=max(r['max_marginal_error'] for r in rows),
                   max_odds_error=max(r['max_log_odds_error'] for r in rows),
                   max_iters=max(r['iterations'] for r in rows),
                   vs_gpu_l1_half=np.sum([r['vs_gpu_l1_half'] for r in rows], axis=0).tolist())
    for key in ('sites', 'pixels', 'first_count', 'first_kept', 'pair_count', 'pairs_kept',
                'known_sites', 'nonempty', 'outside_physical'):
        summary[key] = np.sum([r[key] for r in rows])/2.
    return np.asarray(scenes), np.concatenate(matrix), np.concatenate(teachers), records, summary


def metrics(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    gt, pred = m.sum(-1), m.sum(-2)
    iou = 100.*tp/(gt+pred-tp).clip(min=1.)
    good = m[..., :17, :17].sum((-2, -1))
    geo = 100.*good/(m.sum((-2, -1))-m[..., 17, 17]).clip(min=1.)
    return dict(miou=iou[..., :17].mean(-1), geo=geo, dynamic=iou[..., DYNAMIC].mean(-1),
                no_heavy=np.delete(iou[..., :17], (3, 10), axis=-1).mean(-1),
                bus=iou[..., 3], car=iou[..., 4], ped=iou[..., 7], truck=iou[..., 10],
                ped_recall=100.*tp[..., 7]/gt[..., 7].clip(min=1.),
                ped_precision=100.*tp[..., 7]/pred[..., 7].clip(min=1.)), iou


def partitions(scenes):
    yield 'all', np.ones(len(scenes), dtype=bool)
    for scene in SCENES:
        yield scene, scenes == scene
        yield 'without_'+scene, scenes != scene


def seed_rows(matrix):
    yield 'mean', matrix.mean(0)
    for i in (0, 1):
        yield i, matrix[i]


def attribution(scenes, matrices):
    """Class-specific error sources. Use actual and oracle-occupied readings.

    Compute rates before averaging time and seed. The latter diagnostic holds
    every positive voxel fixed even when the student's vacancy score changes.
    """
    rows = []
    for region, use in partitions(scenes):
        m = matrices[use].sum(0).astype(np.float64)
        for c in (3, 4, 7, 10):
            truth = m[..., c, :]
            n = truth.sum(-1)
            if not n.any():
                continue
            true = truth[..., c]
            pred = m[..., :, c]
            positive = pred.sum(-1)
            data = dict(recall=true, missed=truth[..., 17],
                        wrong_nonempty=truth[..., :17].sum(-1)-true,
                        false_from_empty=pred[..., 17],
                        false_from_nonempty=pred[..., :17].sum(-1)-true,
                        precision=true, iou=true, predicted=positive)
            for k in (0, 3, 4, 7, 10, 11, 15, 16):
                if k != c:
                    data['to_'+str(k)] = truth[..., k]
                    data['from_'+str(k)] = pred[..., k]
            np.testing.assert_array_equal(n, true+data['missed']+data['wrong_nonempty'])
            np.testing.assert_array_equal(positive, true+data['false_from_empty']+data['false_from_nonempty'])
            denom = dict(precision=positive, iou=n+positive-true)
            for name, times in (('current', [0]), ('future', [1, 2, 3, 4])):
                support = n[0, 0, times, 0]
                if not np.all(support > 0):
                    continue
                rates = {key: (100.*val/denom.get(key, n).clip(min=1))[:, :, times].mean((0, 2))
                         for key, val in data.items()}
                for j, mode in enumerate(MODES):
                    for a, kind in enumerate(KINDS):
                        rows.append(dict(region=region, category=c, time=name, mode=mode,
                                         decision=kind, truth=int(support.sum()),
                                         **{key: val[j, a] for key, val in rates.items()}))
    return rows


def calculations(scenes, matrices, teachers):
    scored, channels, external, details = [], [], [], []
    for region, use in partitions(scenes):
        m = matrices[use].sum(0)
        summary, per_category = metrics(m)
        scores = np.stack(list(summary.values()), axis=-1)
        # Both substitution orders split the exact observed mIoU change.
        primary = summary['miou']
        base = primary[:, :1, :, 0]
        joint, gate, label = [primary[..., i] for i in (0, 1, 2)]
        cls = .5*((gate-base)+(joint-label))
        occupancy = .5*((label-base)+(joint-gate))
        np.testing.assert_allclose(cls+occupancy, joint-base, atol=2.e-12)
        groups = [('current', [0]), ('future', [1, 2, 3, 4]), ('two_s', [4])]
        for slot, times in groups:
            value = scores[:, :, times].mean(2)
            classes = per_category[:, :, times, 0, :17].mean(2)
            causes = np.stack((cls[:, :, times].mean(2), occupancy[:, :, times].mean(2)), -1)
            for z, prediction in seed_rows(value):
                by_class = classes.mean(0) if z == 'mean' else classes[z]
                decomposition = causes.mean(0) if z == 'mean' else causes[z]
                for j, mode in enumerate(MODES):
                    tags = dict(region=region, n=int(use.sum()), seed=z, time=slot, mode=mode)
                    values = dict(zip(summary, prediction[j, 0]))
                    scored.append(dict(**tags, **values, gt_gate=prediction[j, 3, 0],
                                       delta=prediction[j, 0, 0]-prediction[0, 0, 0],
                                       class_delta=decomposition[j, 0], gate_delta=decomposition[j, 1]))
                    channels.append(dict(**tags, **{f'class_{c}': v for c, v in enumerate(by_class[j])}))
        for z, pred in seed_rows(primary):
            for j, mode in enumerate(MODES):
                details.append(dict(region=region, seed=z, mode=mode,
                                    **{f't{k}': pred[j, k, 0] for k in range(5)}))
        model, _ = metrics(teachers[use].sum(0))
        for j, name in enumerate(('public', 'lidar')):
            external.append(dict(region=region, n=int(use.sum()), mode=name,
                                 **{k: v[j] for k, v in model.items()}))
    return scored, channels, external, details


def scores(features):
    out = []
    columns = ('scene', 'seed', 'task', 'mode', 'group')
    for region, use in partitions(np.asarray(SCENES)):
        included = set(np.asarray(SCENES)[use])
        bank = defaultdict(lambda: defaultdict(float))
        for row in features:
            if row['scene'] in included:
                item = bank[row['task'], row['mode'], row['group'], row['seed']]
                for k, v in row.items():
                    if k not in columns:
                        item[k] += v
        for task, mode, group in sorted({k[:3] for k in bank}):
            rows = []
            for z in (0, 1):
                vals = bank.get((task, mode, group, z))
                if not vals:
                    continue
                n = vals['n']
                rates = {'n': n}
                for k, value in vals.items():
                    if k == 'n':
                        continue
                    denom = vals['retained'] if task in ('center', 'depth') and k == 'brier' else n
                    if denom > 0:
                        rates[k] = value/denom
                rows.append(rates)
                out.append(dict(region=region, seed=z, task=task, group=group, mode=mode, **rates))
            if len(rows) == 2:
                means = {k: .5*(rows[0][k]+rows[1][k]) for k in rows[0] if k in rows[1]}
                out.append(dict(region=region, seed='mean', task=task, group=group, mode=mode, **means))
    return out


def effects(scored):
    cases = {(r['region'], r['time'], r['seed'], r['mode']): r for r in scored}
    output = []
    contrasts = [('clean', name) for name in MODES[1:]]+[
        ('ray', 'both'), ('self', 'both'), ('marginal', 'both'), ('pairing', 'both'),
        ('both', 'physical'), ('both', 'lidar')]
    for first, last in contrasts:
        for time in ('current', 'future', 'two_s'):
            for metric in ('miou', 'geo', 'dynamic', 'no_heavy', 'ped', 'car', 'bus', 'truck',
                           'ped_precision', 'ped_recall', 'gt_gate'):
                def diff(scene='all', seed='mean'):
                    return cases[scene, time, seed, last][metric]-cases[scene, time, seed, first][metric]
                scenes = [diff(k) for k in SCENES]
                held = [diff('without_'+k) for k in SCENES]
                output.append(dict(first=first, last=last, time=time, metric=metric, delta=diff(),
                                   seed0=diff(seed=0), seed1=diff(seed=1),
                                   positive=sum(d > 0 for d in scenes), **dict(zip(SCENES, scenes)),
                                   omit_min=min(held), omit_max=max(held)))
    return output


def main(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    scenes, mats, teachers, data, support = collect(args.root, args.pilot)
    result, by_class, external, trends = calculations(scenes, mats, teachers)
    before = scores(data)
    delta = effects(result)
    subset = [r for r in result if r['region'] == 'all' and r['seed'] == 'mean']
    checkpoint = json.loads((args.root/'protocol.json').read_text())
    changes = [p for p, sha in checkpoint['files'].items()
               if not Path(p).is_file() or digest(p) != sha]
    args.out.mkdir(parents=True)
    write(args.out/'metrics.csv', subset)
    write(args.out/'all_metrics.csv.gz', result)
    write(args.out/'classes.csv.gz', by_class)
    write(args.out/'times.csv.gz', trends)
    write(args.out/'external.csv', external)
    write(args.out/'effects.csv', delta)
    write(args.out/'errors.csv.gz', attribution(scenes, mats))
    write(args.out/'input.csv.gz', before)
    write(args.out/'input_all.csv', [r for r in before if r['region'] == 'all'
                                      and r['seed'] == 'mean' and r['group'] == 'all'])
    meta = dict(argv=sys.argv, code=digest(__file__), raw=digest(args.root/'manifest.json'),
                pilot=args.pilot, support=support, files_changed_since_capture=changes,
                outputs={f.name: digest(f) for f in sorted(args.out.iterdir())})
    with (args.out/'checks.json').open('x') as file:
        json.dump(meta, file, allow_nan=False, indent=2)
        file.write('\n')
    print(support)
    for row in subset:
        print(row['mode'], row['time'], *(round(row[k], 4) for k in ('miou', 'dynamic', 'geo', 'delta')))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--out', type=Path, default=ROOT/'summary')
    cli.add_argument('--pilot', action='store_true')
    main(cli.parse_args())
