"""Physical-log and scene-deletion sensitivities of v147 held-out scores."""
from argparse import ArgumentParser
import csv
import itertools
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src, outer_v154 as outer


def read(folder, name):
    with (src.ROOT/f'v154_{folder}'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def groups(logs, maps):
    """Flag each held scene only against its corresponding four training scenes."""
    same = []
    for key, table in (('log', logs), ('location', maps)):
        shared = set()
        for held in src.PAIRS.values():
            train = {table[s] for s in src.SIX if s not in held}
            shared.update(s for s in held if table[s] in train)
        yield key+'_shared', tuple(sorted(shared))
        yield key+'_unshared', tuple(s for s in src.SIX if s not in shared)
        if key == 'log':
            same = tuple(s for s in src.SIX if s not in shared)
    for left_out in same:
        yield 'log_unshared_except_'+left_out, tuple(s for s in same if s != left_out)
    for a, b in itertools.combinations(src.SIX, 2):
        yield 'without_'+a+'_'+b, tuple(s for s in src.SIX if s not in (a, b))


def bank():
    """Read exactly the count files checked by the full outer audit."""
    frame = {int(r['frame']): src.SIX.index(r['scene']) for r in read('capture', 'capture')}
    data = {a: np.zeros((2, 6, 5, 18, 18), np.int64) for a in outer.ARMS}
    for r in read('outer', 'students'):
        path = src.ROOT/'v147'/(r['variant']+'.npz')
        src.check(r['archive'] == src.sha(path), 'Updated scores')
        with np.load(path) as d:
            idx = d['index']
            np.add.at(data[r['mode']][int(r['seed'])],
                      ([frame[a] for a in idx[:, 0]], idx[:, 2]), d['counts'])
    return data


def run(out):
    src.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    data = bank()
    rows = read('capture', 'capture')
    logs = {r['scene']: r['log'] for r in rows}
    locations = {r['scene']: r['location'] for r in rows}
    results = []
    for group, cases in groups(logs, locations):
        keep = [src.SIX.index(s) for s in cases]
        scores, labels = outer.stats_for(data, keep)
        for a, b in outer.PAIRS:
            delta = labels[a]-labels[b]
            for seed, vals in outer.seeds(delta):
                result = dict(subset=group, scenes='|'.join(cases), seed=seed, comparison=a+'-'+b)
                for j, tag in enumerate(outer.TAG):
                    result[tag] = vals[j].mean()
                    result['drop_3_4_11_'+tag] = np.delete(vals[j], [3, 4, 11]).mean()
                    g = scores[a, 'geo_'+tag]-scores[b, 'geo_'+tag]
                    result['geo_'+tag] = g.mean() if seed == 'mean' else g[int(seed)]
                results.append(result)
    out.mkdir(exist_ok=False, parents=True)
    src.save(out/'contrasts.csv', results)
    print('Logged', len(results), 'group contrasts')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=src.ROOT/'v154_sites')
    run(parser.parse_args().out)
