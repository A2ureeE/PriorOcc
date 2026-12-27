"""Equal-width 19-label controls and frozen student transfer on three held logs.

Only the original six scenes enter this diagnostic. Reuse the v192 folds,
archived camera outputs and v189 original image features. Never update the
frozen students. No teacher is available to the transferred model at scoring.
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
from tools.eval import audit_v201 as audit, distill_v192 as driver
from tools.eval import fine_v201 as fine, lesson_v201 as lesson


probe, method = driver.probe, driver.method
old, fit, p = driver.old, driver.fit, driver.p
OUT = Path('experiment_reports/v201')
WIDTHS = ('context', *lesson.WIDTHS)


def prepare(x, ids, teacher):
    soft = np.concatenate([teacher[i][1].numpy() for i in ids])
    return fine.design(x, soft)


def train(folder, spec, seed, inputs, teacher, features):
    """Same four training scenes for the teacher readout and FPN transfer."""
    settings, by_scene = None, {}
    for scene in spec['train']:
        book = {}
        for ids, _, x, y in driver.blocks(folder, scene, seed, inputs[scene], features):
            matrix, arms, _ = prepare(x, ids, teacher)
            settings = probe.compare(settings, arms)
            method.reference_targets(book, matrix, x, y)
        by_scene[scene] = book
        print(p.now(), folder.name, seed, 'teacher', scene, flush=True)
    fitted = fit.coefficients(by_scene, spec['train'], settings)
    del by_scene
    joint = {}
    for scene in spec['train']:
        for ids, design, x, y in driver.blocks(folder, scene, seed, inputs[scene], features):
            matrix, arms, _ = prepare(x, ids, teacher)
            probe.compare(settings, arms)
            scores = dict(method.assign.estimates(matrix, x, fitted, settings))
            lesson.add(joint, design, x, y, lesson.signals(scores))
            del matrix, scores
        print(p.now(), folder.name, seed, 'FPN', scene, flush=True)
    models = {w: {role: lesson.solve(*joint[role], w) for role in lesson.ROLES}
              for w in lesson.WIDTHS}
    return settings, fitted, models


def evaluate(folder, seed, scene, frames, features, tracks, models, settings, fitted, teacher):
    summary = {w: [fit.totals() for _ in range(3)] for w in WIDTHS}
    reconstruction = {w: fit.totals() for w in lesson.WIDTHS}
    displacement = defaultdict(lambda: np.zeros(2))
    for ids, design, x, y in driver.blocks(folder, scene, seed, frames, features, tracks):
        recovered = {}
        for w in lesson.WIDTHS:
            student, recovered[w] = lesson.deploy(design, x, models[w])
            method.evaluate(student, x, y, summary[w])
            del student
        # Held teacher is consulted only after all student predictions.
        matrix, arms, moves = prepare(x, ids, teacher)
        probe.compare(settings, arms)
        outcomes = dict(method.assign.estimates(matrix, x, fitted, arms))
        tasks, groups = method.evaluate(outcomes, x, y, summary['context'])
        for name, distance in moves.items():
            for group in ('all', 'mixed', 'single', 'pedestrian', 'same_vehicle', 'vehicle', 'dynamic'):
                use = tasks['labels'].take & groups[group]
                if use.any():
                    displacement[name, group] += [use.sum(), distance[use].sum()]
        target = lesson.signals(outcomes)
        for w in lesson.WIDTHS:
            lesson.audit(reconstruction[w], recovered[w], target, models[w], tasks, groups)
        del matrix, outcomes, target, recovered
    return summary, reconstruction, displacement


def merge(folder, seed, scene, results, reconstruction, changed, summary, errors, deviations):
    for w in WIDTHS:
        for bank, partial in zip(summary[w], results[w]):
            for key, values in partial.items():
                bank[('held', seed, scene, *key)] += values
    for w, metrics in reconstruction.items():
        for key, values in metrics.items():
            for label in (scene, 'all'):
                errors[(w, seed, label, *key)] += values
    for key, (n, value) in changed.items():
        deviations.append(dict(fold=folder.name, seed=seed, scene=scene, shift=key[0],
                               group=key[1], n=n, total=value, mean=value/n))


def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('Use CPU and separate smoke paths')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = p.now()
    info, inputs, teacher, features = driver.verify(args)
    audit.check_transfer(args.results, args.smoke)
    candidates = None
    errors = fit.totals()
    summary = {w: [fit.totals() for _ in range(3)] for w in WIDTHS}
    deviations, fits = [], []
    for fold in info['folds']:
        folder, spec = args.cache/fold, info['plan'][fold]
        held = {s: inputs[fold][s] for s in spec['test']}
        tracks, _ = old.vehicle.masks(folder, held)
        for seed in (0, 1):
            arms, model, students = train(folder, spec, seed, inputs[fold], teacher, features)
            candidates = probe.compare(candidates, arms)
            for w, entries in students.items():
                for role, solution in entries.items():
                    fits.append(dict(fold=fold, seed=seed, width=w, role=role, n=solution.n,
                                     ridge=solution.ridge, parameters=(w+1)*17))
            for scene, ids in held.items():
                records = evaluate(folder, seed, scene, ids, features, tracks, students, arms,
                                   model, teacher)
                merge(folder, seed, scene, *records, summary, errors, deviations)
                print(p.now(), fold, seed, 'held', scene, resource.getrusage(
                    resource.RUSAGE_SELF).ru_maxrss, flush=True)
    report = audit.write(args.out, args.results, summary, errors, deviations, fits)
    paths = [Path(v.__file__) for v in (audit, fine, lesson, method, driver, probe)]
    paths += [Path(__file__), args.results/'manifest.json', args.results/'transfer'/'manifest.json']
    manifest = dict(start=start, end=p.now(), argv=sys.argv, device='cpu', threads=torch.get_num_threads(),
                    smoke=args.smoke, checks=report, ridge=probe.f.RIDGE, penalty=method.PENALTY,
                    roles=lesson.ROLES, lessons=lesson.LESSONS, sizes={k: len(v) for k, v in candidates.items()},
                    plan=info['plan'], original_logs=info['logs'], transferred_model_uses_teacher=False,
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sources={str(s.resolve().relative_to(Path.cwd())): p.ar.digest(s) for s in paths},
                    outputs={s.name: p.ar.digest(s) for s in sorted(args.out.iterdir())})
    with (args.out/'manifest.json').open('x') as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--cache', type=Path, default=probe.capture.WORK)
    ap.add_argument('--results', type=Path, default=probe.OUT)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
