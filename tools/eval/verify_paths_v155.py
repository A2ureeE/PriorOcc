"""Audit the 2 s gate bias change using only the saved v155 winner-host outputs.

For the same gate mixture and semantic classifier, lowering every foreground
threshold can only add nonfree decisions in exact arithmetic. Test necessary
count inequalities at every anchor and family of motion regions. These are
net count differences, not stored sitewise label transitions.
"""
from argparse import ArgumentParser
import csv
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v144 as ref


def lower(meta):
    ratios = np.array([meta[name]['gate_threshold'] for name in ('open', 'winner')])
    if (ratios.shape != (2, 18) or not np.isfinite(ratios).all() or not (ratios > 0).all()
            or not (ratios[:, 17] == 1.).all() or not (ratios[1, :17] < ratios[0, :17]).all()):
        raise ValueError('No strict ordering across all foreground-to-free thresholds')
    return ratios[:, :17].T


def additions(before, after):
    delta = after-before
    if ((delta.sum(1) != 0).any() or (delta[:, :17] < 0).any() or (delta[:, 17] > 0).any()
            or (before < 0).any() or (after < 0).any()):
        raise ValueError('Class count change is inconsistent with nested nonfree predictions')
    occupied = delta[:17, :17]
    correct = int(occupied.trace())
    return correct, int(occupied.sum())-correct, int(delta[17, :17].sum())


def load(path):
    frames, motion = {}, {}
    with gzip.open(path/'counts.csv.gz', 'rt', newline='') as f:
        rows = csv.reader(f)
        if next(rows) != ['scene', 'anchor', 'target', 'trial']+ref.LABELS:
            raise ValueError('Wrong schema')
        for s, a, t, key, *values in rows:
            j = ref.INDEX[s, int(a), int(t), 4]
            if (j, key) in frames:
                raise ValueError('Repeated frame')
            frames[j, key] = np.asarray(values, np.int64).reshape(18, 18)
    with (path/'motion.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            k = (row['scene'], row['class'], row['subset'])
            tag = k, row['trial']
            if tag in motion:
                raise ValueError('Repeated motion row')
            motion[tag] = np.array([int(row[c]) for c in ('boxes', 'voxels', 'same_class', 'nonfree')])
    if len(frames) != 138*8 or len(motion) != len({tag[0] for tag in motion})*8:
        raise ValueError('Incomplete factorial')
    return frames, motion


def run(root, out):
    checks, thresholds = [], []
    for z in (0, 1):
        path = root/f'v155_components_{z}'
        meta = json.loads((path/'run.json').read_text())
        if meta['seed'] != z or meta['host'] != 'winner' or meta['compared_matrices'] != 276:
            raise ValueError('Wrong or unverified run')
        for i, (a, b) in enumerate(lower(meta['parameters'])):
            thresholds.append(dict(seed=z, class_id=i, name=ref.CLASSES[i], open_ratio=a,
                                   winner_ratio=b, relative_change_pct=100*(b/a-1)))
        frames, motion = load(path)
        groups = sorted({k for k, _ in motion})
        for route, semantic in product('ow', repeat=2):
            left, right = route+'o'+semantic, route+'w'+semantic
            counts = [additions(frames[i, left], frames[i, right]) for i in np.flatnonzero(ref.STEP == 4)]
            a, b, c = np.sum(counts, 0)
            for group in groups:
                boxes, n, hit, occ = motion[group, right]-motion[group, left]
                if boxes or n or hit < 0 or occ < hit:
                    raise ValueError('Motion counts violate the fixed-semantic ordering')
            checks.append(dict(seed=z, before=left, after=right, frames=len(counts), regions=len(groups),
                               total=a+b+c, correct=a, wrong_class=b, false_nonfree=c,
                               correct_pct=100*a/(a+b+c), false_nonfree_pct=100*c/(a+b+c)))
    out.mkdir(exist_ok=False, parents=True)
    ref.save(out/'ratios.csv', thresholds)
    ref.save(out/'additions.csv', checks)
    print('Verified', sum(r['frames'] for r in checks), 'anchor pairs,',
          sum(r['regions'] for r in checks), 'motion groups,', len(thresholds), 'thresholds')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v155_thresholds'))
    args = parser.parse_args()
    run(args.root, args.out)
