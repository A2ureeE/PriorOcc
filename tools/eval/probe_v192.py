"""Fit fixed within-fold diagnostics and evaluate only log-clean held scenes.

These are annotations predicted by a linear probe using either student-only
inputs or teacher controls. They are neither model training nor inference.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import capture_v192 as capture, context_v192 as context
from tools.eval import assignment_v192 as assignment, probe_v184 as old

fit, f, p = old.fit, old.f, old.p
OUT = Path('experiment_reports/v192')
CONTRASTS = [('raw', 'original'), ('original', 'own'), ('own', 'student'),
             ('student', 'row'), ('student', 'far'), ('far', 'row'), ('row', 'near'),
             ('near', 'aligned'), ('student', 'local'), ('student', 'aligned'),
             ('half_row', 'aligned'), ('neighbor', 'aligned'), ('aligned', 'fine'),
             ('student', 'fine')]


def verify(args):
    info = json.loads((args.cache/'manifest.json').read_text())
    logs, plan = capture.protocol()
    if (info['device'] != 'cpu' or info['threads'] != 1 or info['smoke'] != args.smoke
            or info['plan'] != plan or info['logs'] != logs or set(info['folds']) != {'A', 'B'}
            or info['original_windows'] != capture.digest(p.ar.MANIFEST)
            or any(info['files'][k] != v for k, v in capture.sources().items())):
        raise ValueError('Changed captured fold or student source')
    source = p.bench.input_cache(p.ar.BASE, mmap=True)
    pack = {k: source[k] for k in ('gt_paths', 'scenes')}
    del source
    train, val = p.bench.scene_split(pack['scenes'], 5)
    teacher, teacher_sha = old.city.load(old.TEACHER, train, pack['gt_paths'])
    if teacher_sha != info['teacher_sha']:
        raise ValueError('Changed teacher source')
    inputs, held = {}, []
    for k, meta in info['folds'].items():
        spec = plan[k]
        inputs[k] = {}
        for z, m in enumerate(meta['models']):
            name = f'{k}_{z}_reflect'
            if (z != m['seed'] or m['model'] != capture.digest(capture.MODELS/(name+'.pt'))
                    or m['score'] != capture.digest(capture.SCORED/(name+'.json'))):
                raise ValueError('Changed student weights')
        if len(meta['models']) != 2:
            raise ValueError('Need both seeds in both folds')
        for scene in spec['train']+spec['test']:
            file = scene+'.npz'
            if meta['outputs'][file] != capture.digest(args.cache/k/file):
                raise ValueError('Changed student arrays')
            frames = [i for i in train if pack['scenes'][i] == scene][2:-4]
            if args.smoke:
                frames = frames[:1]
            ids = [r['index'] for r in meta['frames'] if r['scene'] == scene]
            if ids != frames or any(i in val or i not in teacher for i in ids):
                raise ValueError('Wrong training observations')
            inputs[k][scene] = ids
            if scene in spec['test']:
                held.extend(ids)
        if set(logs[s] for s in spec['test']).intersection(logs[s] for s in spec['train']):
            raise ValueError('A held log leaked into a fit')
    if len(held) != len(set(held)) or len(held) != info['test']:
        raise ValueError('Overlapping held frames')
    return info, inputs, teacher


def blocks(file, seed, ids, teacher, tracks=None):
    with np.load(file, allow_pickle=False) as archive:
        data = {k: archive[k] for k in (*old.FEATURES, *old.TARGETS, 'land')}
        if archive['ids'].tolist() != ids:
            raise ValueError('Different source frame order')
    for i in range(0, len(ids), old.BATCH):
        take = slice(i, i+old.BATCH)
        def flat(a):
            return a.reshape(-1, *a.shape[2:])
        x = {k: flat(data[k][take, seed]) for k in old.FEATURES}
        soft = np.concatenate([teacher[j][1].numpy() for j in ids[take]])
        matrix, arms = context.design(x, soft)
        y = {k: flat(data[k][take]) for k in old.TARGETS}
        y['land'] = flat(data['land'][take, seed])
        if tracks is not None:
            y['same_vehicle'] = np.concatenate([tracks[j] for j in ids[take]])
        yield x, y, matrix, arms


def compare(a, b):
    if a is None:
        return b
    if set(a) != set(b) or any(not np.array_equal(t, b[k]) for k, t in a.items()):
        raise ValueError('Changed estimator definitions')
    return a


def fold_scores(folder, plan, inputs, teacher, tracks, seed, results):
    settings = None
    moments = {}
    for scene in plan['train']:
        scene_stats = {}
        for x, y, matrix, arms in blocks(folder/(scene+'.npz'), seed, inputs[scene], teacher):
            settings = compare(settings, arms)
            assignment.train_moments(scene_stats, matrix, x, y)
        moments[scene] = scene_stats
        print(p.now(), folder.name, 'fit statistics', seed, scene, flush=True)
    fits = fit.coefficients(moments, plan['train'], settings)
    del moments
    for scene in plan['test']:
        for x, y, matrix, arms in blocks(folder/(scene+'.npz'), seed, inputs[scene], teacher, tracks):
            compare(settings, arms)
            for report, values in zip(results, assignment.evaluate(matrix, x, y, fits, settings)):
                for key, vector in values.items():
                    report[('held', seed, scene, *key)] += vector
        print(p.now(), folder.name, 'held', seed, scene, resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss, flush=True)
    return settings


def rows(bank, kind):
    for row in old.rows(bank, kind == 'channels'):
        row.pop('protocol')
        if kind == 'pairs':
            row['margin'] = row.pop('brier')
            row['tie_percent'] = row.pop('rate')
        elif kind == 'scores' and row['task'] in ('site0', 'site1'):
            row['rate'] = None
        yield row


def differences(data, kind):
    higher = kind == 'pairs'
    key = 'margin' if higher else 'brier'
    index = defaultdict(dict)
    for row in data:
        index[row['task'], row['group'], row['scene'], row['seed']][row['arm']] = row
    for (task, group, scene, seed), scores in index.items():
        if scene != 'all' or seed != 'mean':
            continue
        for left, right in CONTRASTS:
            if left not in scores or right not in scores:
                continue
            def diff(s, z):
                local = index[task, group, s, z]
                a, b = local[left], local[right]
                if a['n'] != b['n']:
                    raise ValueError('Different support across controls')
                return (b[key]-a[key]) * (1. if higher else -1.)
            scenes = sorted(s for t, g, s, z in index if t == task and g == group
                            and s != 'all' and z == 'mean')
            shifts = [diff(s, 'mean') for s in scenes]
            a, b = scores[left], scores[right]
            yield dict(task=task, group=group, baseline=left, addition=right, n=a['n'],
                       base=a[key], new=b[key], gain=diff('all', 'mean'),
                       accuracy_change=(b['accuracy']-a['accuracy']) if 'accuracy' in a else None,
                       seed0=diff('all', 0), seed1=diff('all', 1), logs=len(shifts),
                       positive=sum(d > 0 for d in shifts), worst=min(shifts) if shifts else None,
                       best=max(shifts) if shifts else None)


def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('Use CPU and separate diagnostic paths')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = p.now()
    info, inputs, teacher = verify(args)
    files = [Path(__file__), Path(context.__file__), Path(assignment.__file__),
             Path(old.__file__), Path(old.city.__file__), Path(fit.__file__), Path(f.__file__),
             Path(old.audit.__file__), Path(old.vehicle.__file__), old.vehicle.SOURCE]
    sources = {str(v.resolve().relative_to(Path.cwd())): capture.digest(v) for v in files}
    results = [fit.totals() for _ in range(3)]
    settings, instances = None, []
    for k in info['folds']:
        spec = info['plan'][k]
        held = {s: inputs[k][s] for s in spec['test']}
        tracks, support = old.vehicle.masks(args.cache/k, held)
        instances.extend(support)
        for z in (0, 1):
            settings = compare(settings, fold_scores(args.cache/k, spec, inputs[k],
                                                      teacher, tracks, z, results))
    args.out.mkdir(parents=True, exist_ok=False)
    old.audit.save(args.out/'instances.csv', instances)
    for kind, values in zip(('scores', 'channels', 'pairs'), results):
        items = list(rows(values, kind))
        if not items and args.smoke:
            print('No smoke support', kind, flush=True)
            continue
        old.save(args.out/f'{kind}.csv.gz', items)
        old.audit.save(args.out/f'{kind}_delta.csv', list(differences(items, kind)))
        if kind != 'channels':
            old.audit.save(args.out/f'{kind}_all.csv', [r for r in items if r['group'] == 'all'])
    manifest = dict(argv=sys.argv, start=start, end=p.now(), smoke=args.smoke,
                    scripts=sources, inputs=info, device='cpu', threads=torch.get_num_threads(),
                    training_split_only=True, runtime_teacher=False, ridge=f.RIDGE,
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                    size={k: len(v) for k, v in settings.items()}, contrasts=CONTRASTS,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    outputs={v.name: capture.digest(v) for v in sorted(args.out.iterdir())})
    with (args.out/'manifest.json').open('x') as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--cache', type=Path, default=capture.WORK)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
