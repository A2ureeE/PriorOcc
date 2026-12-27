"""Cross-fit fixed train-only probes of annotation residuals and retained sites.

This program does not attach a teacher to a student, read a development
frame or train an occupancy model. Intermediate fits are discarded.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import capture_v184 as capture, readout_v184 as fit, city_supervision as city
from tools.eval import check_v161 as audit
from tools.eval import sky_v184 as sky, instances_v184 as vehicle


f, p = fit.features, capture.p
TEACHER = Path('work_dirs/v106_teacher.pt')
LOGS = Path('experiment_reports/v167_inventory/splits.csv')
PRIOR = Path('experiment_reports/v170_share/manifest.json')
OUT = Path('experiment_reports/v184')
FEATURES = ('anchor', 'average', 'q', 'candidate', 'mass', 'band', 'profile')
TARGETS = ('hd', 'hc', 'center_d', 'center_c')
BATCH = 4


def verify(args):
    root = args.cache/args.mode
    info = json.loads((root/'manifest.json').read_text())
    scenes = info['scenes']
    if (info['mode'] != args.mode or info['smoke'] != args.smoke or info['threads'] != 1
            or info['device'] != 'cpu' or info['gap'] != 4 or len(scenes) != 6
            or p.ar.digest(Path(capture.__file__)) != info['sources']['tools/eval/capture_v184.py']
            or p.ar.digest(p.ar.MANIFEST) != info['windows']
            or [p.ar.digest(p.paths(args.mode, seed)) for seed in (0, 1)] != info['models']):
        raise ValueError('Unmatched input capture')
    for file, value in info['outputs'].items():
        if value != p.ar.digest(root/file):
            raise ValueError('Altered captured array')
    with LOGS.open() as file:
        logs = {r['scene']: r['driving_log'] for r in csv.DictReader(file) if r['scene'] in scenes}
    if set(logs) != set(scenes) or len(set(logs.values())) != 4:
        raise ValueError('Expected four original training logs')
    src = p.bench.input_cache(p.ar.BASE, mmap=True)
    pack = {k: src[k] for k in ('gt_paths', 'scenes')}
    del src
    train, val = p.bench.scene_split(pack['scenes'], 5)
    loaded, teacher_sha = city.load(TEACHER, train, pack['gt_paths'])
    if teacher_sha != info['teacher_sha'] or tuple(info['dynamic']) != f.DYNAMIC:
        raise ValueError('Mismatched sky teacher or dynamic label set')
    inputs = {}
    for scene in scenes:
        seq = [i for i in train if pack['scenes'][i] == scene]
        expected = seq[2:-4]
        inputs[scene] = expected[:1] if args.smoke else expected
    frames = [(i, scene, Path(pack['gt_paths'][i]).parent.name) for scene in scenes for i in inputs[scene]]
    if (any(i in val or i not in loaded for i, _, _ in frames) or
            len(frames) != (6 if args.smoke else 206) or
            frames != [(r['index'], r['scene'], r['token']) for r in info['frames']]):
        raise ValueError('Unexpected training window, label or teacher order')
    return info, inputs, logs, loaded, teacher_sha


def upstream(seed):
    """Independent v170 training capture. Never a design feature."""
    records = json.loads(PRIOR.read_text())
    source, = [r for r in records['origins'] if r['seed'] == seed]
    path = capture.base.WORK/f'reflect_{seed}.npz'
    if source['capture'] != p.ar.digest(path):
        raise ValueError('Unexpected v170 evidence')
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ('hf', 'hp', 'hd', 'hc', 'hclass', 'hprior', 'hdepth')}


def match(ref, ids, data, seed):
    t, k, cell = np.where(data['hc'].transpose(0, 2, 1) >= 0)
    c = data['hc'][t, cell, k]
    a = data['anchor'][t, seed, cell]
    estimates = dict(hf=ids[t], hp=cell, hd=data['hd'][t, cell, k], hc=c,
                     hclass=a.argmax(1), hprior=a[np.arange(len(c)), c],
                     hdepth=(88*data['profile'][t, seed, cell, -1]).round().astype(int))
    use = np.isin(ref['hf'], ids)
    for name, value in estimates.items():
        if not np.array_equal(ref[name][use], value):
            raise ValueError('Disagreement with v170 training export '+name)
    return len(c)


def blocks(path, seed, teacher, ids, ref=None, tracks=None):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in (*FEATURES, *TARGETS, 'land')}
        observed = archive['ids']
    if not np.array_equal(observed, ids):
        raise ValueError('Capture frames out of order')
    if ref is not None:
        match(ref, observed, data, seed)
    for begin in range(0, len(ids), BATCH):
        pick = slice(begin, begin+BATCH)
        def flat(a):
            return a.reshape(-1, *a.shape[2:])
        x = {k: flat(data[k][pick, seed]) for k in FEATURES}
        y = {k: flat(data[k][pick]) for k in TARGETS}
        y['land'] = flat(data['land'][pick, seed])
        if tracks is not None:
            y['same_vehicle'] = np.concatenate([tracks[i] for i in ids[pick]])
        soft = np.concatenate([teacher[i][1].numpy() for i in ids[pick]])
        yield x, y, f.design(x, soft)


def scene_scores(args, seed, info, inputs, logs, teacher, tracks):
    systems, chronology, settings = {}, {}, None
    root = args.cache/args.mode
    known = upstream(seed) if args.mode == 'reflect' else None
    for scene, frames in inputs.items():
        record = {}
        for x, y, (matrix, arms) in blocks(root/(scene+'.npz'), seed, teacher, frames, known):
            if settings is None:
                settings = arms
            elif any(not np.array_equal(a, settings[k]) for k, a in arms.items()):
                raise ValueError('Changed probe specification')
            tasks, _ = f.observations(x, y)
            fit.add_moments(record, matrix, tasks, x['anchor'])
        systems[scene] = record
        chronology[scene] = fit.splits(info['scenes'], logs, scene)
        print(p.now(), args.mode, seed, 'statistics', scene, flush=True)
    del known
    fixed = {train: fit.coefficients(systems, train, settings)
             for train in sorted({tr for d in chronology.values() for tr in d.values()})}
    del systems
    main, detail = fit.totals(), fit.totals()
    for scene, frames in inputs.items():
        for x, y, raw in blocks(root/(scene+'.npz'), seed, teacher, frames, tracks=tracks):
            result = {}
            for protocol, train in chronology[scene].items():
                if train not in result:
                    result[train] = fit.score_split(raw, x, y, settings, fixed[train])
                for dest, src in zip((main, detail), result[train]):
                    for key, value in src.items():
                        dest[(protocol, seed, scene, *key)] += value
        print(p.now(), args.mode, seed, 'held', scene, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              flush=True)
    return main, detail, chronology, {k: len(v) for k, v in settings.items()}


def rows(bank, details=False):
    """Pool raw counts per seed. Never average across different supported classes."""
    totals = fit.totals()
    for key, vec in bank.items():
        protocol, seed, scene, arm, task, group = key
        totals[protocol, seed, 'all', arm, task, group] += vec
    full = {**bank, **totals}
    by_seed = defaultdict(dict)
    for (protocol, seed, scene, arm, task, group), (n, score, hit, support) in full.items():
        if n <= 0:
            raise ValueError('Unsupported estimate')
        item = dict(n=n, brier=score/n)
        if details:
            item['positive'] = hit
            group = (audit.LABELS if task == 'class17' else f.GROUPS)[group]
        else:
            item.update(accuracy=100.*hit/n)
            if task not in ('class17', 'group9'):
                item['rate'] = 100.*support/n
        by_seed[protocol, scene, arm, task, group][seed] = item
    for key, matched in by_seed.items():
        protocol, scene, arm, task, group = key
        if set(matched) == {0, 1}:
            matched['mean'] = {k: .5*(v+matched[1][k]) for k, v in matched[0].items()}
        for seed, data in matched.items():
            result = dict(protocol=protocol, seed=seed, scene=scene, arm=arm, task=task, group=group,
                          **data)
            if not details:
                result.setdefault('rate', None)
            yield result


def differences(items):
    """Only subtract scores of fits on identical within-student test support."""
    index = defaultdict(dict)
    for r in items:
        index[r['protocol'], r['task'], r['group'], r['seed'], r['scene']][r['arm']] = r
    comparisons = [('student', 'aligned'), ('row', 'aligned'), ('half_row', 'aligned'),
                   ('neighbor', 'aligned'), ('h8', 'aligned'), ('v8', 'aligned'),
                   ('row', 'groups'), ('groups', 'mean'), ('mean', 'compatible'),
                   ('compatible', 'aligned'), ('student', 'row'), ('raw', 'student')]
    for (protocol, task, group, seed, scene), scores in index.items():
        if seed != 'mean' or scene != 'all':
            continue
        for before, after in comparisons:
            if before not in scores or after not in scores:
                continue
            a, b = scores[before], scores[after]
            if a['n'] != b['n']:
                raise ValueError('Different denominators')
            def gap(k, s):
                z = index[protocol, task, group, k, s]
                return z[before]['brier']-z[after]['brier']
            scenes = sorted({s for h, t, g, z, s in index if (h, t, g, z) == (
                protocol, task, group, 'mean') and s != 'all' and before in index[h, t, g, z, s]})
            changes = [gap('mean', s) for s in scenes]
            yield dict(protocol=protocol, task=task, group=group, baseline=before, addition=after,
                       n=a['n'], base=a['brier'], new=b['brier'], lower=a['brier']-b['brier'],
                       accuracy_change=b.get('accuracy', 0.)-a.get('accuracy', 0.),
                       seed0=gap(0, 'all'), seed1=gap(1, 'all'), scenes=len(scenes),
                       positive=sum(x > 0 for x in changes), worst=min(changes) if changes else None,
                       best=max(changes) if changes else None)


def save(path, data):
    with gzip.GzipFile(filename=str(path), mode='xb', mtime=0) as compressed:
        with io.TextIOWrapper(compressed, newline='') as file:
            writer = csv.DictWriter(file, list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


def support(path, values):
    """An interrupted run may have finished both target-only summaries."""
    if path.exists():
        with path.open() as file:
            rows = list(csv.DictReader(file))
        if rows != [{k: str(v) for k, v in row.items()} for row in values]:
            raise ValueError('Different training support from the interrupted run')
    else:
        audit.save(path, values)


def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('Use one CPU thread and a separate smoke path')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = p.now()
    info, inputs, logs, teacher, digest = verify(args)
    print(start, 'checked all teacher and student identities', flush=True)
    root = args.out/args.mode
    root.mkdir(parents=True, exist_ok=True)
    if {k.name for k in root.iterdir()} - {'sky.csv', 'instances.csv'}:
        raise FileExistsError(root)
    sysinfo = [Path(__file__), Path(f.__file__), Path(fit.__file__), Path(city.__file__), Path(sky.__file__),
               Path(capture.__file__), Path(audit.__file__), LOGS, PRIOR, Path(vehicle.__file__), vehicle.SOURCE,
               Path('experiment_reports/v106_teacher_cache.json')]
    sources = {str(s.resolve().relative_to(Path.cwd())): p.ar.digest(s) for s in sysinfo}
    support(root/'sky.csv', list(sky.rows(args.cache/args.mode, info['scenes'])))
    tracks, instances = vehicle.masks(args.cache/args.mode, inputs)
    support(root/'instances.csv', instances)
    bank, pieces = {}, {}
    for seed in (0, 1):
        main, detail, splits, sizes = scene_scores(args, seed, info, inputs, logs, teacher, tracks)
        bank.update(main)
        pieces.update(detail)
    numeric = list(rows(bank))
    details = list(rows(pieces, True))
    save(root/'held.csv.gz', numeric)
    save(root/'class_parts.csv.gz', details)
    audit.save(root/'scores.csv', [r for r in numeric if r['scene'] == 'all' and r['group'] == 'all'])
    audit.save(root/'paired.csv', list(differences(numeric)))
    audit.save(root/'classes.csv', list(differences(details)))
    stats = dict(start=start, end=p.now(), argv=sys.argv, device='cpu', threads=torch.get_num_threads(),
                 torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 training_only=True, inference=False, ridge=f.RIDGE, methods=sizes, labels=f.GROUPS,
                 teacher_sha=digest, files=sources, drive_logs=logs, fits=splits,
                 cache=info, outputs={k.name: p.ar.digest(k) for k in sorted(root.iterdir())})
    with (root/'manifest.json').open('x') as file:
        json.dump(stats, file, indent=2, allow_nan=False)
        file.write('\n')
    print(p.now(), 'done', args.mode, len(numeric), len(details), flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--cache', type=Path, default=capture.WORK)
    ap.add_argument('--mode', choices=('before', 'reflect'), required=True)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
