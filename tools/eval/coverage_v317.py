"""Combine out-of-log support statistics with the actual depth mass as denominator."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import csv
import json

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def combine(root, tag):
    groups = []
    used = []
    paths = {}
    for fold in range(4):
        src = root/tag/str(fold)/'record.json'
        rec = json.loads(src.read_text())
        if (rec['kind'] != tag or rec['fold'] != fold or rec['smoke'] or not rec['hold']
                or set(rec['hold']) & set(rec['train'])
                or digest(src.parent/'weights.npz') != rec['hash']):
            raise ValueError('Training provenance mismatch')
        used.extend(rec['hold'])
        paths[str(src)] = digest(src)
        groups.append(np.array(rec['held_bins']))
    if sorted(used) != list(range(242)):
        raise ValueError('Incomplete or repeated held frames')
    rows = []
    for i, v in enumerate([*groups, np.stack(groups).sum(0)]):
        m, y, s, sq, ys = v.sum(0)
        rows.append(dict(model=tag, fold=i if i < 4 else 'all', mass=m, occupied=y/m,
                         predicted=s/m, brier=sq/m, occupied_mean=ys/y, empty_mean=(s-ys)/(m-y),
                         occupied_after=ys/s))
    return paths, rows


def main(args):
    inputs, values = {}, []
    for tag in ('occupancy','displaced','clear','roll'):
        files, rows = combine(args.root, tag)
        inputs.update(files)
        values.extend(rows)
        print(tag, rows[-1]['occupied_after'])
    args.out.mkdir(parents=True)
    target = args.out/'coverage.csv'
    with target.open('x', newline='') as f:
        table = csv.DictWriter(f, list(values[0]))
        table.writeheader()
        table.writerows(values)
    data = dict(inputs=inputs, program=digest(Path(__file__)), results=digest(target))
    (args.out/'record.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports/v317_prior'))
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
