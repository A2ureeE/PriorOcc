"""Matched fixed-vs-alternating grid pairs with exact per-frame marginal exposure."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import temporal_grid_v203 as tg, measure_metric_v199 as metric_data

reg, cov, require = tg.reg, tg.cov, tg.require
ROUTES = tuple((m, m) for m in tg.MODES)+tuple(
    edge for a, b in tg.PAIRS.values() for edge in ((a, b), (b, a)))
N, VEHICLE = len(tg.GROUPS), list(tg.DYNAMIC)
COMPONENTS = ('current', 'history', 'overlap', 'union')
PAIRED = ('current_x2', 'history_x2', 'repeat_x2', 'alternating_x2', 'phase_ab', 'phase_ba')


def read_rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def vector(frame, moving, ids):
    label = frame.label[ids]
    counts = np.bincount(label, minlength=17)
    live = ids[moving[ids]]
    people = live[frame.label[live] == 7]
    return np.array([len(ids), counts[11:17].sum(), counts[11], counts[15], counts[VEHICLE].sum(),
                     counts[7], counts[2]+counts[6], counts[4], counts[3]+counts[10], len(live),
                     len(people), np.unique(frame.owner[live]).size, np.unique(frame.owner[people]).size],
                    dtype=np.int64)


def paired(table, a, b, parity):
    fixed, mixed = table[a, a]+table[b, b], table[a, b]+table[b, a]
    require(np.array_equal(fixed[:2], mixed[:2]), 'Non-identical frame exposure in paired comparison')
    require(np.array_equal(mixed[3]-fixed[3], fixed[2]-mixed[2]), 'Inconsistent repeated support')
    ab, ba = table[a, b][3], table[b, a][3]
    return np.stack([fixed[0], fixed[1], fixed[3], mixed[3], ab if parity else ba, ba if parity else ab])


def compare(old, now, mapping, moving, kind, current):
    transported, counts, result = {}, {}, {}
    for mode in tg.MODES:
        targets = mapping[old.hits[mode][kind]]
        matched = np.unique(targets[targets >= 0])
        transported[mode] = matched
        counts[mode] = vector(now, moving, matched)
    for prev, mode in ROUTES:
        both = np.union1d(transported[prev], now.hits[mode][kind])
        total = vector(now, moving, both)
        a, b = current[mode], counts[prev]
        result[prev, mode] = np.stack([a, b, a+b-total, total])
    return result


def validate(reference, supplement, archive, expected):
    compared = Counter()
    for folder in (reference, supplement):
        for row in read_rows(folder/'classes.csv'):
            mode, name = row['mode'], row['group']
            if row['split'] != 'total' or name not in tg.GROUPS:
                continue
            n = tg.GROUPS.index(name)
            require(archive['surface', 'rigid', mode, mode][0, n] == int(row['first_covered']),
                    'Mismatched class coverage for '+mode+' '+name)
            compared['classes'] += 1
        for row in read_rows(folder/'rays.csv'):
            if row['split'] != 'total':
                continue
            for key in ('compatible', 'lidar'):
                require(expected[row['mode']][key] == int(row[key]), 'Different depth evidence')
                compared['depth'] += 1
    require(compared['depth'] == 2*(len(tg.base.EXPERIMENT)+1), 'Missing grid control')
    return compared


def score(root, reference, extra, out):
    require(not out.exists(), 'Expected new report directory')
    reg.windows.worker_init(0)
    ds, raw = metric_data.train(root)
    meta = json.loads((reference/'summary.json').read_text())
    metric_meta = json.loads((extra/'summary.json').read_text())
    require(meta['train'] == metric_meta['train'] == ds.identity and
            meta['geometry_sha256'] == reg.digest(Path(tg.grid.__file__)) and
            meta['runner_sha256'] == reg.digest(Path(tg.base.__file__)) and
            metric_meta['metric_sha256'] == reg.digest(Path(tg.metric.__file__)), 'Changed reference')
    tracks = tg.Tracks(raw)
    archive = defaultdict(lambda: np.zeros((len(COMPONENTS), N), np.int64))
    contrasts = defaultdict(lambda: np.zeros((len(PAIRED), N), np.int64))
    gates, controls, split_n = defaultdict(Counter), defaultdict(Counter), Counter()
    support, frames = defaultdict(lambda: np.zeros(N, np.int64)), []
    then = perf_counter()
    cached, previous_index, count = None, -1, 0
    rank, scene_rank = {}, Counter()
    for j, frame in enumerate(ds.infos):
        key = frame['scene_name']
        rank[j] = scene_rank[key]
        scene_rank[key] += 1
    for i, t in enumerate(ds.indices):
        if previous_index != t-1:
            cached = tg.make_frame(ds, raw, tracks, t-1)
            count += 1
        old, now = cached, tg.make_frame(ds, raw, tracks, t)
        count += 1
        layouts, moving, checks, shift = tg.transport(old, now)
        speed = 'under_40cm' if shift < .4 else 'at_least_40cm'
        splits = ('total', meta['light'][now.scene], speed, now.scene)
        split_n.update(splits)
        eligible = vector(now, moving, np.flatnonzero(now.label < 17))
        for split in splits:
            support[split] += eligible
            for (motion, group), stats in checks.items():
                gates[split, motion, group].update(stats)
        for mode, row in now.controls.items():
            controls[mode].update(row)
        for kind in tg.EVIDENCE:
            current = {m: vector(now, moving, now.hits[m][kind]) for m in tg.MODES}
            for motion in tg.MOTION:
                table = compare(old, now, layouts[motion], moving, kind, current)
                for (p, c), record in table.items():
                    archive[kind, motion, p, c] += record
                if motion != 'rigid':
                    continue
                for experiment, (a, b) in tg.PAIRS.items():
                    values = paired(table, a, b, rank[t] % 2)
                    for split in splits:
                        contrasts[split, kind, experiment] += values
                    change = values[3]-values[2]
                    frames.append(dict(scene=now.scene, token=now.token, translation_m=round(shift, 5),
                                       evidence=kind, pair=experiment, **{
                        name: int(change[j]) for j, name in enumerate(tg.GROUPS)
                        if name in ('all', 'static', 'road', 'manmade', 'dyn8', 'pedestrian',
                                    'moving', 'moving_pedestrian', 'moving_instances', 'moving_ped_instances')}))
        cached, previous_index = now, t
        if i % 30 == 0:
            print('paired', i+1, now.scene, round(perf_counter()-then, 1), 's', flush=True)

    repeated = validate(reference, extra, archive, controls)
    results = []
    for (kind, motion, p, c), values in sorted(archive.items()):
        for j, group in enumerate(tg.GROUPS):
            here, history, overlap, union = map(int, values[:, j])
            require(0 <= overlap <= min(here, history) and union <= support['total'][j]
                    and union == here+history-overlap, 'Invalid overlap or repeated evidence')
            results.append(dict(evidence=kind, registration=motion, previous=p, current=c, group=group,
                                visible=int(support['total'][j]), present=here, prior=history,
                                overlap=overlap, added=union-here, union=union))
    paired_rows = []
    for (split, kind, tag), values in sorted(contrasts.items()):
        for j, name in enumerate(tg.GROUPS):
            here, history, fixed, mixed, ab, ba = map(int, values[:, j])
            require(ab+ba == mixed and max(mixed, fixed) <= 2*support[split][j], 'Invalid phase accounting')
            paired_rows.append(dict(split=split, evidence=kind, pair=tag, group=name,
                                  visible=int(support[split][j]), current_x2=here, prior_x2=history,
                                  repeat_x2=fixed, alternating_x2=mixed, delta_x2=mixed-fixed,
                                  phase_ab=ab, phase_ba=ba))
    gate_rows = [dict(split=split, registration=m, group=group, **v)
                 for (split, m, group), v in sorted(gates.items())]
    out.mkdir(parents=True, exist_ok=False)
    cov.write_rows(out/'routes.csv', results)
    cov.write_rows(out/'contrasts.csv', paired_rows)
    cov.write_rows(out/'frame_deltas_x2.csv', frames)
    cov.write_rows(out/'alignment.csv', gate_rows)
    report = dict(train=ds.identity, anchors=len(ds), frames_loaded=count, split_n=split_n, scenes=meta['light'],
                  logs=meta['distinct_logs'], controls=repeated, modes=tg.MODES, pairs=tg.PAIRS,
                  seconds=perf_counter()-then, implementation=reg.digest(Path(tg.__file__)),
                  runner=reg.digest(Path(__file__)), coverage=reg.digest(reference/'summary.json'),
                  metric=reg.digest(extra/'summary.json'),
                  annotations=reg.digest(raw.meta/'sample_annotation.json'))
    (out/'summary.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--reference', type=Path, default=Path('experiment_reports/v199_coverage'))
    cli.add_argument('--extra', type=Path, default=Path('experiment_reports/v199_metric'))
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    score(args.root.resolve(), args.reference, args.extra, args.out)
