"""Recompute scene metrics from replay archives, retaining frame-level counts."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_priorocc_v7 import bench, summary


def compare_replays(dirs, out):
    """Same-weight clean comparison. Count label changes even outside the mask."""
    refs = {}
    with out.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['run', 'model', 'seed', 'sha256', 'miou', 'miou17', 'ms',
                         'p90_ms', 'peak_mib', 'changed', 'voxels', 'delta_miou'])
        for root in dirs:
            with (root / 'audit.csv').open() as src:
                rows = list(csv.DictReader(src))
            for r in rows:
                if (r['mode'], r['scene'], r['readout']) != ('clean', 'all', 'joint'):
                    continue
                name, seed = r['model'], r['seed']
                key = r['checkpoint_sha256']
                path = root / f'{name}_{seed}_clean.npz'
                ref_path, ref_score = refs.setdefault(key, (path, float(r['miou'])))
                with np.load(path) as cur, np.load(ref_path) as ref:
                    np.testing.assert_array_equal(cur['ids'], ref['ids'])
                    p, q = cur['pred'], ref['pred']
                    assert p.shape == q.shape == (len(cur['ids']), 200, 200, 16)
                    stats = summary(cur['cm'][:, 0].sum(0))
                    writer.writerow([root.name, name, seed, key, r['miou'], stats['miou17'],
                                     r['ms'], r['p90_ms'], r['peak_mib'], np.count_nonzero(p != q),
                                     p.size, float(r['miou']) - ref_score])


def report(dirs, out):
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'metrics.csv').open('w', newline='') as f, \
            gzip.GzipFile(filename=str(out / 'counts.csv.gz'), mode='wb', mtime=0) as compressed, \
            io.TextIOWrapper(compressed, newline='') as counts:
        raw = csv.writer(counts, lineterminator='\n')
        raw.writerow(['model', 'seed', 'mode', 'readout', 'frame', 'scene', 'ms', 'peak_mib',
                      'max_dfree'] + [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        writer = None
        seen = set()
        for root in dirs:
            with (root / 'audit.csv').open() as src:
                rows = list(csv.DictReader(src))
            for row in rows:
                if row['readout'] != 'joint' or row['scene'] != 'all':
                    continue
                key = tuple(row[k] for k in ('model', 'seed', 'mode'))
                if key in seen:
                    raise ValueError(f'Duplicate replay {key}')
                seen.add(key)
                with np.load(root / ('_'.join(key) + '.npz')) as a:
                    cms, ids = a['cm'], a['ids']
                    times, peaks, delta = a['elapsed'], a['peak'], a['delta']
                    scenes = a.get('scenes')
                if len(set(ids)) != len(ids) or len(cms) != len(ids):
                    raise ValueError(f'Incomplete validation {key}')
                if scenes is None:
                    # Initial v7 replay used the sorted, chronological mini index.
                    parts = [r for r in rows if r['model'] == key[0] and r['seed'] == key[1]
                             and r['mode'] == key[2] and r['readout'] == 'joint' and r['scene'] != 'all']
                    scenes = np.repeat([r['scene'] for r in parts], [int(r['frames']) for r in parts])
                pair = tuple(np.unique(scenes))
                if pair not in bench.MINI_FOLDS:
                    raise ValueError(f'Unknown validation pair {pair}')
                full = [s for s, n in bench.MINI_SIZES.items() for _ in range(n)]
                _, expected = bench.scene_split(full, bench.MINI_FOLDS.index(pair))
                np.testing.assert_array_equal(ids, expected)
                np.testing.assert_array_equal(scenes, np.asarray(full)[expected])
                for j, readout in enumerate(('joint', 'binary')):
                    for i, frame in enumerate(ids):
                        raw.writerow([*key, readout, frame, scenes[i], times[i], peaks[i],
                                      delta[i], *cms[i, j].ravel()])
                    for scene in ('all', *np.unique(scenes)):
                        take = (scenes == scene) if scene != 'all' else np.ones(len(ids), bool)
                        metrics = summary(cms[take, j].sum(0))
                        original = next(r for r in rows if r['model'] == key[0] and r['seed'] == key[1]
                                        and r['mode'] == key[2] and r['readout'] == readout and r['scene'] == scene)
                        for k in ('miou', 'geo', 'ped', 'road', 'car'):
                            np.testing.assert_allclose(metrics[k], float(original[k]), atol=1e-8)
                        result = {**original, **metrics}
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(result)
                    if key[2] == 'clean':
                        s = summary(cms[:, j].sum(0))
                        print(*key, readout, 'mIoU / fixed17 / GT-present / Geo / ped:',
                              *(round(s[k], 3) for k in ('miou', 'miou17', 'miou_present', 'geo', 'ped')),
                              f'{np.median(times[5:]):.2f}ms {max(peaks):.1f}MiB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dirs', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--compare', action='store_true', help='Compare with first replay of each weight file')
    args = parser.parse_args()
    (compare_replays if args.compare else report)(args.dirs, args.out)
