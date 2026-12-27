"""Test reconstruction and downstream residual transfer on held driving logs.

Frozen student inputs plus original FPN only in the student branch. A second
branch reproduces teacher scores strictly for the reconstruction audit.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import transfer_v192 as method, probe_v192 as probe

old, fit, p = probe.old, probe.fit, probe.p
SOURCE = Path('experiment_reports/v189/sources.json')
OUT = probe.OUT/'transfer'
WIDTHS = (256, 512)
PAIRS = [('direct', a) for a in method.TARGETS]+[
    ('row', 'near'), ('near', 'aligned'), ('half_row', 'aligned'), ('neighbor', 'aligned')]


def verify(args):
    manifest = json.loads((args.results/'manifest.json').read_text())
    for file, digest in {**manifest['scripts'], **{str(args.results/k): v
                        for k, v in manifest['outputs'].items()}}.items():
        if p.ar.digest(Path(file)) != digest:
            raise ValueError('Changed primary score or code '+file)
    info, inputs, teacher = probe.verify(args)
    if manifest['inputs'] != info or manifest['ridge'] != probe.f.RIDGE:
        raise ValueError('Different primary input cache')
    meta = json.loads(SOURCE.read_text())
    if (not meta['training_only'] or meta['backbone'] != p.ar.digest(p.ar.BACKBONE)
            or meta['windows'] != p.ar.digest(p.ar.MANIFEST)
            or meta['features'] != p.ar.digest(p.ar.BASE)):
        raise ValueError('Expected v189 FPN cache')
    pack = p.bench.input_cache(p.ar.BASE, mmap=True)
    for k, fold in info['folds'].items():
        for rec in fold['frames']:
            i = rec['index']
            if (i not in inputs[k][rec['scene']] or pack['scenes'][i] != rec['scene']
                    or Path(pack['gt_paths'][i]).parent.name != rec['token']):
                raise ValueError('Different FPN frame or log')
    return info, inputs, teacher, pack['feats']


def blocks(folder, scene, seed, ids, features, tracks=None):
    """Load complete chronological blocks, all filtered from the six training scenes."""
    with np.load(folder/(scene+'.npz'), allow_pickle=False) as archive:
        data = {k: archive[k] for k in (*old.FEATURES, *old.TARGETS, 'land')}
        if archive['ids'].tolist() != ids:
            raise ValueError('Different sequence order')
    for index in range(0, len(ids), old.BATCH):
        where = slice(index, index+old.BATCH)
        frames = ids[where]
        def flat(v):
            return v.reshape(-1, *v.shape[2:])
        x = {k: flat(data[k][where, seed]) for k in old.FEATURES}
        y = {k: flat(data[k][where]) for k in old.TARGETS}
        y['land'] = flat(data['land'][where, seed])
        if tracks is not None:
            y['same_vehicle'] = np.concatenate([tracks[j] for j in frames])
        net = torch.stack([features[j].float() for j in frames]).numpy()
        yield frames, method.image(net), x, y


def estimates(teacher, ids, x, fits):
    soft = np.concatenate([teacher[j][1].numpy() for j in ids])
    matrix, arms = probe.context.design(x, soft)
    return method.signals(matrix, x, fits, arms)


def training(folder, spec, seed, inputs, teacher, features):
    """Replicate the teacher first. Each fit uses the same four local scenes."""
    settings, contexts = None, {}
    for scene in spec['train']:
        moments = {}
        for x, y, matrix, arms in probe.blocks(folder/(scene+'.npz'), seed, inputs[scene], teacher):
            settings = probe.compare(settings, method.reference_arms(arms))
            method.reference_targets(moments, matrix, x, y)
        contexts[scene] = moments
    fits = fit.coefficients(contexts, spec['train'], settings)
    del contexts
    totals = {}
    for scene in spec['train']:
        for ids, design, x, y in blocks(folder, scene, seed, inputs[scene], features):
            signal, values = estimates(teacher, ids, x, fits)
            method.contributions(totals, design, x, y, signal)
            del values, signal
        print(p.now(), folder.name, 'student regression', seed, scene, flush=True)
    models = {w: {k: method.solve(*totals[k], w) for k in method.ROLES} for w in WIDTHS}
    return fits, models


def held(folder, seed, scene, ids, features, teacher, tracks, fits, models):
    aggregate = {w: [fit.totals() for _ in range(3)] for w in WIDTHS}
    reconstruct = {w: {} for w in WIDTHS}
    verified = [fit.totals() for _ in range(3)]
    for frames, design, x, y in blocks(folder, scene, seed, ids, features, tracks):
        # These predictions require no teacher at all. Make all of them and
        # score against the held targets before constructing teacher features.
        recovered = {}
        for w in WIDTHS:
            preds, recovered[w] = method.deploy(design, x, models[w])
            tasks, groups = method.evaluate(preds, x, y, aggregate[w])
            del preds
        oracle, scores = estimates(teacher, frames, x, fits)
        method.evaluate(scores, x, y, verified)
        for w in WIDTHS:
            method.audit_reconstruction(reconstruct[w], recovered[w], oracle, models[w],
                                        tasks, groups)
        del scores, oracle, recovered
    return aggregate, reconstruct, verified[0]


def reference_check(results, observed):
    """Match every re-read 17-category and site Brier with the primary report."""
    expected = {}
    with gzip.open(results/'scores.csv.gz', 'rt') as file:
        for row in csv.DictReader(file):
            if (row['task'] not in ('class17', 'site0', 'site1', 'group9') or row['scene'] == 'all'
                    or row['arm'] not in ('raw', 'student', *method.SIGNALS) or row['seed'] == 'mean'):
                continue
            key = int(row['seed']), row['scene'], row['arm'], row['task'], row['group']
            expected[key] = (float(row['n']), float(row['brier']))
    if not expected or set(observed) != set(expected):
        raise ValueError('Primary report changed supports')
    drift = max(abs(observed[k][1]/observed[k][0]-expected[k][1]) for k in observed)
    if drift > 1.e-9 or any(observed[k][0] != expected[k][0] for k in observed):
        raise ValueError('Teacher predictions differ from primary readouts')
    return dict(rows=len(observed), maximum_brier_difference=float(drift))


def recovery(bank):
    full = defaultdict(lambda: np.zeros(5))
    for (w, z, scene, *key), value in bank.items():
        for label in ('all', scene):
            full[(w, z, label, *key)] += value
    for (width, seed, scene, role, arm, group), (n, zero, constant, error, inner) in full.items():
        yield dict(width=width, seed=seed, scene=scene, task=role, group=group, arm=arm,
                   n=n, zero=zero, train_mean=constant, error=error, dot=inner,
                   vs_zero=1.-error/zero if zero else None,
                   vs_train_mean=1.-error/constant if constant else None)


def differences(rows, kind):
    values = defaultdict(dict)
    for r in rows:
        values[r['width'], r['scene'], r['seed'], r['task'], r['group']][r['arm']] = r
    higher = kind == 'pairs'
    field = 'margin' if higher else 'brier'
    for (w, scene, seed, task, group), table in values.items():
        if scene != 'all' or seed != 'mean':
            continue
        for base, arm in PAIRS:
            def gain(name, z):
                pair = values[w, name, z, task, group]
                a, b = pair[base], pair[arm]
                if a['n'] != b['n']:
                    raise ValueError('Unpaired scores')
                return (b[field]-a[field])*(1. if higher else -1.)
            shifts = [gain(s, 'mean') for a, s, z, t, g in values if (a, z, t, g)
                      == (w, 'mean', task, group) and s != 'all']
            l, r = table[base], table[arm]
            yield dict(width=w, task=task, group=group, baseline=base, addition=arm,
                       n=l['n'], base=l[field], new=r[field], gain=gain('all', 'mean'),
                       accuracy_change=r['accuracy']-l['accuracy'] if 'accuracy' in l else None,
                       seed0=gain('all', 0), seed1=gain('all', 1), logs=len(shifts),
                       positive=sum(x > 0 for x in shifts), worst=min(shifts) if shifts else None,
                       best=max(shifts) if shifts else None)


def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('Use a CPU and a new smoke directory')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = p.now()
    info, inputs, teacher, features = verify(args)
    summary = {w: [fit.totals() for _ in range(3)] for w in WIDTHS}
    reconstruction, reference, records = {}, {}, []
    for k, fold in info['folds'].items():
        folder, spec = args.cache/k, info['plan'][k]
        tracks, _ = old.vehicle.masks(folder, {s: inputs[k][s] for s in spec['test']})
        for seed in (0, 1):
            fits, models = training(folder, spec, seed, inputs[k], teacher, features)
            for w, entries in models.items():
                for label, m in entries.items():
                    records.append(dict(fold=k, seed=seed, width=w, role=label,
                                        n=m.n, ridge=m.ridge, parameters=(w+1)*17))
            for scene in spec['test']:
                estimates, recovery_data, checks = held(
                    folder, seed, scene, inputs[k][scene], features, teacher, tracks, fits, models)
                for w, group in estimates.items():
                    for total, partial in zip(summary[w], group):
                        for key, value in partial.items():
                            total[('held', seed, scene, *key)] += value
                    for key, value in recovery_data[w].items():
                        reconstruction[(w, seed, scene, *key)] = value
                for key, value in checks.items():
                    reference[(seed, scene, *key)] = value
                print(p.now(), k, seed, 'held', scene, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      flush=True)
    checked = reference_check(args.results, reference)
    args.out.mkdir(parents=True, exist_ok=False)
    old.audit.save(args.out/'reconstruction.csv', list(recovery(reconstruction)))
    old.audit.save(args.out/'fit.csv', records)
    for j, kind in enumerate(('scores', 'channels', 'pairs')):
        rows = [dict(width=w, **r) for w, parts in summary.items() for r in probe.rows(parts[j], kind)]
        old.save(args.out/(kind+'.csv.gz'), rows)
        old.audit.save(args.out/(kind+'_delta.csv'), list(differences(rows, kind)))
    files = [Path(__file__), Path(method.__file__), Path(probe.__file__), SOURCE,
             args.results/'manifest.json']
    info = dict(start=start, end=p.now(), argv=sys.argv, smoke=args.smoke, reference=checked,
                sources={str(v.resolve().relative_to(Path.cwd())): p.ar.digest(v) for v in files},
                outputs={v.name: p.ar.digest(v) for v in sorted(args.out.iterdir())},
                student_uses_teacher_at_test=False, reconstructor_uses_teacher_for_metric=True,
                coefficient=1., penalty=method.PENALTY, device='cpu', threads=torch.get_num_threads(),
                torch=str(torch.__version__), python=sys.version, numpy=np.__version__,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (args.out/'manifest.json').open('x') as file:
        json.dump(info, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=probe.capture.WORK)
    ap.add_argument('--results', type=Path, default=probe.OUT)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
