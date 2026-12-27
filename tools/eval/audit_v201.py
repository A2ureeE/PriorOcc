"""Reproduce v192 endpoint risks and pool per-fold evidence independently."""
from collections import defaultdict

import numpy as np

from tools.eval import fine_v201 as fine, lesson_v201 as lesson
from tools.eval import check_v192 as check, probe_v192 as probe


def check_transfer(source, smoke):
    previous = check.verify(source/'transfer', smoke)
    if previous['penalty'] != lesson.parent.PENALTY or previous['coefficient'] != 1.:
        raise ValueError('Different transfer protocol')


def differences(rows, kind):
    values = defaultdict(dict)
    drives = defaultdict(set)
    for row in rows:
        key = row['width'], row['task'], row['group']
        values[(*key, row['scene'], row['seed'])][row['arm']] = row
        if row['seed'] == 'mean' and row['scene'] != 'all':
            drives[key].add(row['scene'])
    higher = kind == 'pairs'
    field = 'margin' if higher else 'brier'
    for (w, task, group, scene, seed), table in values.items():
        if scene != 'all' or seed != 'mean':
            continue
        plan = fine.COMPARE if w == 'context' else lesson.COMPARE
        for before, after in plan:
            def gain(s, z):
                rec = values[w, task, group, s, z]
                a, b = rec[before], rec[after]
                if a['n'] != b['n']:
                    raise ValueError('Different target masks')
                return (b[field]-a[field])*(1. if higher else -1.)
            held = [gain(s, 'mean') for s in sorted(drives[w, task, group])]
            l, r = table[before], table[after]
            yield dict(width=w, task=task, group=group, baseline=before, addition=after,
                       n=l['n'], base=l[field], new=r[field], gain=gain('all', 'mean'),
                       accuracy_change=r['accuracy']-l['accuracy'] if 'accuracy' in l else None,
                       seed0=gain('all', 0), seed1=gain('all', 1), logs=len(held),
                       positive=sum(v > 0 for v in held), worst=min(held) if held else None,
                       best=max(held) if held else None)


def reference(source, rows, kind):
    """Compare every old supported scene, seed, role and subgroup."""
    field = 'margin' if kind == 'pairs' else 'brier'
    def key(row, width, name):
        return (str(width), str(row['seed']), row['scene'], name, row['task'], row['group'])
    expected, actual = {}, {}
    for name, mapping in (('', dict(fine='aligned', aligned='reference', raw='raw')),
                          ('transfer', dict(direct='direct'))):
        for row in check.read(source/name/(kind+'.csv.gz')):
            if row['arm'] not in mapping or row['task'] not in {
                    'site0', 'site1', 'class17', 'group9', 'pair_first', 'pair_site'}:
                continue
            id_ = key(row, row.get('width', 'context'), mapping[row['arm']])
            expected[id_] = [float(row['n']), float(row[field])]
    for row in rows:
        include = ('raw', 'reference', 'aligned') if row['width'] == 'context' else ('direct',)
        if row['arm'] not in include:
            continue
        actual[key(row, row['width'], row['arm'])] = [row['n'], row[field]]
    if not expected or set(expected) != set(actual):
        raise ValueError('Different v192 endpoint supports')
    error = max(abs(expected[k][1]-actual[k][1]) for k in expected)
    if error > 1.e-9 or any(expected[k][0] != actual[k][0] for k in expected):
        raise ValueError('Different v192 endpoint predictions')
    return dict(rows=len(actual), maximum_difference=error)


def reconstruction(errors):
    for (w, z, s, role, arm, group), (n, base, fixed, residual) in errors.items():
        yield dict(width=w, seed=z, scene=s, task=role, group=group,
                   arm=arm, n=n, zero=base, train_mean=fixed, error=residual,
                   vs_zero=1.-residual/base if base else None,
                   vs_train_mean=1.-residual/fixed if fixed else None)


def write(out, source, summary, errors, shifts, fits):
    # Every student's design, regularization and target mask must be unchanged.
    if list(check.read(source/'transfer'/'fit.csv')) != [
            {k: str(v) for k, v in r.items()} for r in fits]:
        raise ValueError('Different v192 student regularization')
    result, records = {}, {}
    for i, kind in enumerate(('scores', 'channels', 'pairs')):
        rows = [dict(width=w, **r) for w, groups in summary.items()
                for r in probe.rows(groups[i], kind)]
        result[kind] = reference(source, rows, kind)
        records[kind] = rows
    out.mkdir(parents=True, exist_ok=False)
    check.save(out/'reconstruction.csv', list(reconstruction(errors)))
    check.save(out/'movement.csv', shifts)
    check.save(out/'fit.csv', fits)
    for kind, rows in records.items():
        probe.old.save(out/(kind+'.csv.gz'), rows)
        check.save(out/(kind+'_delta.csv'), list(differences(rows, kind)))
    result['channel_sums'] = check.check_terms(out)
    stable = [r for kind in ('scores', 'pairs') for r in check.stability(out, kind)]
    check.save(out/'stability.csv', stable)
    result['contrasts'] = len(stable)
    return result
