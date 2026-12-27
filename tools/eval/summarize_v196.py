"""Data-only account of fixed-network raster trials on the common physical support."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import math


def summarize(rows):
    keys = ('scene','seed','group','mode')
    records = {tuple(r[k] for k in keys):r for r in rows}
    scenes,seeds,groups,modes = (sorted({r[k] for r in rows}) for k in keys)
    if (len(seeds)!=2 or len(scenes)!=6 or len(modes)!=8 or len(groups)!=9
            or len(records)!=len(rows) or len(rows)!=len(seeds)*len(scenes)*len(groups)*len(modes)):
        raise ValueError('Expected the entire six-scene trial')
    metrics = [m for m in rows[0] if m not in keys+('n',)]
    for g in groups:
        for s in scenes:
            mass = {float(records[s,j,g,m]['n']) for j in seeds for m in modes}
            if len(mass)!=1 or min(mass)<0 or int(min(mass))!=min(mass):
                raise ValueError('Mismatched support')
    pooled = []
    for g in groups:
        for m in modes:
            all_rows = [records[s,j,g,m] for j in seeds for s in scenes]
            n = sum(float(r['n']) for r in all_rows)
            if n<1:
                raise ValueError('Empty pooled support')
            averages = {col:sum(float(r[col]) for r in all_rows)/n for col in metrics}
            if any(not math.isfinite(v) or v<0 for v in averages.values()):
                raise ValueError('Non-finite metric')
            check = {col+'_positive':sum(float(r[col])>float(records[r['scene'],r['seed'],g,'original'][col])
                                         for r in all_rows) for col in ('base_near','anchor_hit','joint_p')}
            pooled.append(dict(mode=m,group=g,n=int(n)//2,**averages,**check))
    return pooled


def main(root):
    info = json.loads((root/'inputs.json').read_text())
    if info['smoke'] or info['count']!=206:
        raise ValueError('Expected full fixed-weight probe')
    with (root/'probes.csv').open(newline='') as f:
        rows = summarize(list(csv.DictReader(f)))
    with (root/'pooled.csv').open('x',newline='') as f:
        table = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
