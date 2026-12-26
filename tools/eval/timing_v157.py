"""v152 paired timing audit from recorded CSVs only. No PyTorch or GPU."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path('experiment_reports/v152')
SCENES = {'scene-0103': range(39, 79), 'scene-0553': range(79, 120),
          'scene-0796': range(202, 242), 'scene-0916': range(242, 283)}
NAMES = ('original', 'repeat', 'fused')
SEEDS = (0, 1)
FRAMES = {i: (s, i-ids.start, ids.stop-i-1) for s, ids in SCENES.items() for i in ids}
KEYS = tuple(itertools.product(SEEDS, FRAMES))
TIMING = ('n', 'median_ms', 'p90_ms', 'mean_ms', 'fps', 'hot_peak_extra_mib')


def check(condition, why):
    if not condition:
        raise ValueError(why)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_text())


def unique(rows, expected, index):
    records = {}
    for row in rows:
        key = index(row)
        check(key not in records, 'Duplicate record')
        records[key] = row
    check(set(records) == set(expected), 'Missing or unexpected record')
    return records


def single(x, memory):
    x, memory = np.asarray(x, float), np.asarray(memory, float)
    check(len(x) and len(memory) == len(x) and np.isfinite(x).all() and
          np.isfinite(memory).all() and (x > 0).all() and (memory > 0).all(), 'Invalid timing')
    return dict(n=len(x), median_ms=np.median(x), p90_ms=np.percentile(x, 90),
                mean_ms=x.mean(), fps=1000*len(x)/x.sum(), hot_peak_extra_mib=memory.max())


def paired(a, b):
    """a is the reference and b the candidate. ms are paired at the same input."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    check(a.shape == b.shape and a.ndim == 1 and len(a) and np.isfinite(a+b).all()
          and (a > 0).all() and (b > 0).all(), 'Invalid timing pair')
    delta = a-b
    return dict(n=len(a), wins=int((delta > 0).sum()), original_ms=a.mean(), candidate_ms=b.mean(),
                mean_saved_ms=delta.mean(), median_saved_ms=np.median(delta),
                median_original_ms=np.median(a), median_candidate_ms=np.median(b),
                p90_original_ms=np.percentile(a, 90), p90_candidate_ms=np.percentile(b, 90),
                p99_original_ms=np.percentile(a, 99), p99_candidate_ms=np.percentile(b, 99),
                original_fps=1000*len(a)/a.sum(), candidate_fps=1000*len(b)/b.sum(),
                speed_pct=100*(a.sum()/b.sum()-1), latency_drop_pct=100*(1-b.sum()/a.sum()),
                above50_original=int((a > 50).sum()), above50_candidate=int((b > 50).sum()))


def pair_records(rows):
    lookup = unique(rows, ((z, i, m) for z, i in KEYS for m in NAMES),
                    lambda r: (int(r['seed']), int(r['id']), r['mode']))
    pairs = {}
    for z in SEEDS:
        for j, (i, (s, offset, remaining)) in enumerate(FRAMES.items()):
            first = (j+z) % 2
            data = dict(seed=z, index=i, scene=s, offset=offset, remaining=remaining,
                        hot=offset >= 2, eligible=offset >= 2 and remaining >= 4,
                        original_place=first)
            for name, place in zip(NAMES, (first, 2, 1-first)):
                row = lookup[z, i, name]
                check(row['hot'] == str(data['hot']) and int(row['place']) == place,
                      'Warmup or run order mismatch')
                data[name] = float(row['elapsed_ms'])
                data[name+'_extra_mib'] = float(row['extra_mib'])
            pairs[z, i] = data
    for n in NAMES:
        single([r[n] for r in pairs.values()], [r[n+'_extra_mib'] for r in pairs.values()])
    return pairs


def slices(pairs):
    base = list(pairs.values())
    hot = [r for r in base if r['hot']]
    yield 'all', base
    yield 'warmup', [r for r in base if not r['hot']]
    yield 'hot', hot
    yield 'forecast_eligible', [r for r in hot if r['eligible']]
    yield 'tail', [r for r in hot if not r['eligible']]
    yield 'excluding_kernel_frame', [r for r in hot if r['index'] != 41]
    yield 'drop_third_per_scene', [r for r in hot if r['offset'] >= 3]
    for s in SCENES:
        yield 'without_'+s, [r for r in hot if r['scene'] != s]
    for s in ('all', *SCENES):
        for z in ('both', *SEEDS):
            selected = [r for r in hot if (s == 'all' or r['scene'] == s)
                        and (z == 'both' or r['seed'] == z)]
            name = f'{s}_{z}'
            if s != 'all' or z != 'both':
                yield name, selected
            for place in (0, 1):
                yield name+'_original_'+('first' if not place else 'second'), [
                    r for r in selected if r['original_place'] == place]
    for s in SCENES:
        for block in range(4):
            yield f'block_{s}_{block}', [r for r in hot if r['scene'] == s and
                                         (r['offset']-2)//10 == block]


def contrasts(pairs):
    for subset, rows in slices(pairs):
        for a, b in (('original', 'fused'), ('repeat', 'fused'), ('original', 'repeat')):
            m1 = [r[a+'_extra_mib'] for r in rows]
            m2 = [r[b+'_extra_mib'] for r in rows]
            yield dict(subset=subset, reference=a, candidate=b,
                       first=sum(r['original_place'] == 0 for r in rows),
                       **paired([r[a] for r in rows], [r[b] for r in rows]),
                       original_peak_extra_mib=max(m1), candidate_peak_extra_mib=max(m2),
                       mean_paired_extra_drop_mib=np.mean(np.subtract(m1, m2)))


def swaps(pairs):
    """Descriptive sign swaps of complete scenes, both checkpoints move together."""
    for a, b in (('original', 'fused'), ('repeat', 'fused'), ('original', 'repeat')):
        d = np.array([sum(r[a]-r[b] for r in pairs.values() if r['scene'] == s and r['hot'])
                      for s in SCENES])
        patterns = list(itertools.product((0, 1), repeat=4))
        stat = (1-2*np.asarray(patterns))@d/sum(r['hot'] for r in pairs.values())
        for pattern, val in zip(patterns, stat):
            yield dict(reference=a, candidate=b, swapped=''.join(map(str, pattern)),
                       mean_saved_ms=val, ge=int((stat >= stat[0]-1.e-12).sum()))


def isolated(root):
    output, errors = [], []
    for seed in SEEDS:
        log = read(root/f'isolated_{seed}.csv')
        ref = load(root/f'kernel_{seed}.json')
        check(len(log) == 80 and ref['hits'] > 0, 'Missing isolated timings')
        for j, row in enumerate(log):
            expected = ('original', 'fused')[(j//2+j)%2]
            check(int(row['rep']) == j//2 and row['mode'] == expected, 'Isolated order')
        groups = ['both', 'original_first', 'original_second']
        for place, group in enumerate(groups, -1):
            elapsed, memory = [], []
            for method in ('original', 'fused'):
                take = [r for r in log if r['mode'] == method and (place < 0 or int(r['rep'])%2 == place)]
                values = [float(r['elapsed_ms']) for r in take]
                sizes = [float(r['extra_mib']) for r in take]
                measured = single(values, sizes)
                if place < 0:
                    errors.extend([abs(ref[method]['median_ms']-measured['median_ms']),
                                   abs(ref[method]['extra_mib']-max(sizes))])
                elapsed.append(values)
                memory.append(max(sizes))
            output.append(dict(seed=seed, order=group, **paired(*elapsed),
                               median_ratio=np.median(elapsed[0])/np.median(elapsed[1]),
                               peak_extra_original=memory[0], peak_extra_fused=memory[1],
                               peak_drop_pct=100*(1-memory[1]/memory[0])))
    return output, errors


def run(root):
    pairs = pair_records(read(root/'frames.csv'))
    ref = unique(read(root/'speed.csv'), itertools.product(SEEDS, NAMES),
                 lambda r: (int(r['seed']), r['mode']))
    kernels, errors = isolated(root)
    for (z, method), row in ref.items():
        take = [r for r in pairs.values() if r['seed'] == z and r['hot']]
        observed = single([r[method] for r in take], [r[method+'_extra_mib'] for r in take])
        for field in TIMING:
            errors.append(abs(float(row[field])-observed[field]))
    check(np.isfinite(errors).all() and max(errors) < 1.e-9, 'Speed table differs')
    tables = dict(latency=list(contrasts(pairs)), scene_swaps=list(swaps(pairs)),
                  isolated=kernels, frame_pairs=list(pairs.values()))
    return pairs, tables, dict(hot=sum(r['hot'] for r in pairs.values()), pairs=len(pairs),
                               timing_fields=len(errors), timing_max_error=float(max(errors)))
