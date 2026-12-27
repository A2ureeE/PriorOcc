"""Measure where extra false detections arise before changing the training objective."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v287 as audit

digest = audit.dev.digest


def rows(data, split, arm, baseline):
    """A source is the true class at a voxel reported as the target class."""
    index = list(data['arms']).index
    new, old = [data['cm'][index(k)].mean(0) for k in (arm, baseline)]
    np.testing.assert_array_equal(new.sum(-1), old.sum(-1))
    for k, windows in enumerate((slice(0, 1), slice(1, 5))):
        now, prev = [v[:, windows].sum(1) for v in (new, old)]
        for c in range(17):
            visible = now[:, c].sum(-1)
            absent = visible == 0
            a, b = [v[:, :, c] for v in (now, prev)]
            diff = a - b
            for src in range(18):
                fp0, fp1, delta = [float(m[:, src].sum()) for m in (b, a, diff)]
                yield dict(split=split, model=arm, reference=baseline, horizon=['now', 'future'][k],
                           prediction=c, truth=src, kind='tp' if c == src else 'fp',
                           previous=fp0, current=fp1, delta=delta, absent_change=float(diff[absent, src].sum()),
                           absent=float(a[absent, src].sum()), support=int(visible.sum()))


def main(args):
    inputs = {}
    results = []
    for split in ('train', 'test'):
        path = args.root/split
        record = path/'record.json'
        inputs[str(record)] = digest(record)
        data = audit.read(path, split)['counts']
        results.extend(rows(data, split, args.model, args.baseline))
    args.out.mkdir(parents=True)
    target = args.out/'sources.csv'
    with target.open('x', newline='') as f:
        w = csv.DictWriter(f, list(results[0]))
        w.writeheader()
        w.writerows(results)
    info = dict(inputs=inputs, program=digest(Path(__file__)), output=digest(target))
    (args.out/'record.json').write_text(json.dumps(info, indent=2)+'\n')
    for key in ('train', 'test'):
        for c in (2, 6, 7, 9):
            line = [r for r in results if r['split']==key and r['prediction']==c and
                    r['kind']=='fp' and r['horizon']=='future']
            top = sorted(line, key=lambda r: abs(r['delta']), reverse=True)[:4]
            print(key, c, *[sum(r[k] for r in line) for k in ('current','delta','absent_change')],
                  [(r['truth'],r['delta']) for r in top])


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('experiment_reports/v312'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default='refit')
    p.add_argument('--baseline', default='raw')
    main(p.parse_args())
