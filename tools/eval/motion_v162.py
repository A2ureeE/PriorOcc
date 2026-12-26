"""Exact symmetric decomposition of moving-object entry hits from archived counts.

Only Python's standard library is needed. Fractions are retained until export.
The visible entry and vacancy supports are different and are never merged.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

SCENES = ('scene-0103', 'scene-0553', 'scene-0796', 'scene-0916')
PARTS = ('entered', 'vacated')
DEFAULT = ('v146:open,winner', 'v148:local,ray,shift', 'v150:longer,reflect')
ZERO = (0, 0, 0, 0)


def check_count(item):
    boxes, n, hit, u = item
    if item == ZERO:
        return
    if not (0 < boxes <= n and 0 <= hit <= u <= n):
        raise ValueError('Invalid box, visible voxel, hit or nonfree count')


def pool(rec, scenes, k, c, part):
    return tuple(map(sum, zip(*(rec.get((s, k, c, part), ZERO) for s in scenes))))


def validate(rec, expected=None):
    support = {}
    for key, counts in rec.items():
        scene, k, c, part = key
        if (scene not in ('all', *SCENES) or k not in range(1, 5) or c not in (4, 7)
                or part not in PARTS or counts == ZERO):
            raise ValueError('Unexpected motion group')
        check_count(counts)
        support[key] = counts[:2]
    for k, c, part in product(range(1, 5), (4, 7), PARTS):
        if rec.get(('all', k, c, part)) != pool(rec, SCENES, k, c, part):
            raise ValueError('Scene sum does not match all-scene counts')
    if expected is not None and support != expected:
        raise ValueError('Different entry/vacancy support by scene, class or horizon')
    return support


def load(root, specs):
    bank, sources = {}, []
    support = None
    for spec in specs:
        version, _, selected = spec.partition(':')
        methods = set(selected.split(',')) if selected else set()
        path = root/version/'motion.csv'
        raw = path.read_bytes()
        groups = defaultdict(dict)
        for r in csv.DictReader(raw.decode('utf-8-sig').splitlines()):
            if (methods and r['method'] not in methods) or r['attribute'] != 'moving' or r['subset'] not in PARTS:
                continue
            step = F(r['seconds'])*2
            if step.denominator != 1:
                raise ValueError('Invalid lead time')
            key = (r['scene'], int(step), int(r['class']), r['subset'])
            record = groups[r['method'], int(r['seed'])]
            if key in record:
                raise ValueError('Duplicate motion group')
            record[key] = tuple(int(r[col]) for col in ('boxes', 'voxels', 'same_class', 'nonfree'))
        names = selected.split(',') if selected else sorted({m for m, _ in groups})
        if not names or set(groups) != set(product(names, (0, 1))):
            raise ValueError('Expected both matched seeds for each method in '+spec)
        for name in names:
            tag = version+'/'+name
            if tag in bank:
                raise ValueError('Repeated version and method')
            bank[tag] = [groups[name, z] for z in (0, 1)]
            for record in bank[tag]:
                support = validate(record, support)
        sources.append(dict(path=str(path), selected=names, sha256=sha256(raw).hexdigest()))
    return bank, sources, len(support)


def ratio(a, b):
    return F(a, b) if b else None


def rates(entered, vacated):
    for counts in (entered, vacated):
        check_count(counts)
    _, n, hit, u = entered
    _, m, old, stale = vacated
    q = ratio(hit, u)
    p = ratio(u, n)
    if q is not None and p*q != ratio(hit, n):
        raise ArithmeticError('Broken product identity')
    return dict(hit=ratio(hit, n), coverage=p, conditional=q, wrong=ratio(u-hit, n),
                vacated=ratio(stale, m), vacated_same=ratio(old, m))


def difference(a, b):
    """The second argument is the candidate. Both interactions receive half weight."""
    d = {'d_'+key: None if a[key] is None or b[key] is None else b[key]-a[key] for key in a}
    if d['d_conditional'] is None:
        d['coverage_part'] = d['conditional_part'] = None
    else:
        d['coverage_part'] = d['d_coverage']*(a['conditional']+b['conditional'])/2
        d['conditional_part'] = d['d_conditional']*(a['coverage']+b['coverage'])/2
        if d['coverage_part']+d['conditional_part'] != d['d_hit']:
            raise ArithmeticError('Entry decomposition failed')
    return d


def average(rows):
    return {k: None if any(r[k] is None for r in rows) else sum(r[k] for r in rows)/len(rows)
            for k in rows[0]}


def joint(d, *, quality=False, no_growth=False):
    """A strict gain must also reduce nonfree occupancy at vacancies."""
    return bool(d['d_hit'] is not None and d['d_hit'] > 0 and d['d_vacated'] is not None
                and d['d_vacated'] < 0
                and (not (quality or no_growth) or
                     (d['d_conditional'] is not None and d['d_conditional'] > 0))
                and (not no_growth or d['d_coverage'] <= 0))


def scopes():
    yield 'all', SCENES
    for s in SCENES:
        yield s, (s,)
        yield 'without_'+s, tuple(x for x in SCENES if x != s)


def pairs(bank):
    """Main comparisons and controls sharing the same teacher or training budget."""
    for name in bank:
        if name == 'v146/open':
            continue
        controls = ['v146/open', 'v146/winner']
        if name in ('v148/local', 'v148/ray'):
            controls.append('v148/shift')
        if name == 'v150/reflect':
            controls.append('v150/longer')
        if name.startswith('v160/'):
            controls.append('v148/local')
        for ref in controls:
            if ref in bank and ref != name:
                yield ref, name


def grouped(rows):
    yield '0', rows[0]
    yield '1', rows[1]
    yield 'mean', average(rows)


def as_pct(values):
    return {key: '' if v is None else round(float(100*v), 12) for key, v in values.items()}


def summaries(bank):
    scores, contrasts, robust = [], [], []
    checked = missing = 0
    for k, c in product(range(1, 5), (4, 7)):
        results = defaultdict(dict)
        for scope, scenes in scopes():
            rates_by_model = {}
            for tag, records in bank.items():
                per_seed = []
                for rec in records:
                    e, v = [pool(rec, scenes, k, c, part) for part in PARTS]
                    per_seed.append(rates(e, v))
                base = dict(scope=scope, seconds=k/2, class_id=c,
                            entered_boxes=e[0], entered_voxels=e[1], vacated_boxes=v[0], vacated_voxels=v[1])
                rates_by_model[tag] = per_seed
                for seed, x in grouped(per_seed):
                    scores.append(dict(**base, model=tag, seed=seed, **as_pct(x)))
            for ref, tag in pairs(bank):
                changes = [difference(a, b) for a, b in zip(rates_by_model[ref], rates_by_model[tag])]
                results[ref, tag][scope] = changes
                for seed, d in grouped(changes):
                    if d['coverage_part'] is None:
                        missing += 1
                    else:
                        if d['coverage_part']+d['conditional_part'] != d['d_hit']:
                            raise ArithmeticError('Seed average changed the additive identity')
                        checked += 1
                    contrasts.append(dict(**base, reference=ref, candidate=tag, seed=seed,
                                          **as_pct(d)))
        for (ref, tag), per_scope in results.items():
            seeds = per_scope['all']
            mean = average(seeds)
            loo = [average(per_scope['without_'+s]) for s in SCENES]
            if any(v is None for d in [*seeds, *loo] for v in d.values()):
                raise ValueError('Missing support in pooled or leave-one-out results')
            bounds = dict(hit_min=min(x['d_hit'] for x in loo),
                          coverage_max=max(x['d_coverage'] for x in loo),
                          conditional_min=min(x['d_conditional'] for x in loo),
                          vacated_max=max(x['d_vacated'] for x in loo))
            individual = {f'{metric}_{z}': x[metric] for z, x in enumerate(seeds)
                          for metric in ('d_hit', 'd_coverage', 'd_conditional', 'd_vacated')}
            robust.append(dict(reference=ref, candidate=tag, seconds=k/2, class_id=c,
                               **as_pct(mean), **as_pct(individual),
                               **{'loo_'+key: value for key, value in as_pct(bounds).items()},
                               joint_mean=int(joint(mean)), joint_both=int(all(map(joint, seeds))),
                               better_conditional_both=int(all(joint(x, quality=True) for x in seeds)),
                               no_growth_both=int(all(joint(x, no_growth=True) for x in seeds)),
                               joint_loo=int(all(map(joint, loo))),
                               no_growth_loo=int(all(joint(x, no_growth=True) for x in loo))))
    return scores, contrasts, robust, checked, missing


def run(root, out, specs):
    bank, sources, size = load(root, specs)
    if 'v146/open' not in bank or 'v146/winner' not in bank:
        raise ValueError('Both matched v146 baselines are required')
    scores, deltas, robust, checked, missing = summaries(bank)
    checks = dict(models=list(bank), sources=sources, seeds=[0, 1], scenes=SCENES,
                  supports_per_seed=size, exact_identities=checked, undefined_components=missing,
                  units='percent and percentage points', arithmetic='exact rational before CSV rounding')
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('rates', scores), ('decomposition', deltas), ('robustness', robust)]:
        with (out/(name+'.csv')).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (out/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print('Models', list(bank), 'checked', checked, 'undefined', missing)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v162'))
    parser.add_argument('--sources', nargs='+', default=DEFAULT, metavar='VERSION[:METHOD,...]')
    parser.add_argument('--add', nargs='+', default=(), metavar='VERSION[:METHOD,...]')
    args = parser.parse_args()
    run(args.root, args.out, [*args.sources, *args.add])
