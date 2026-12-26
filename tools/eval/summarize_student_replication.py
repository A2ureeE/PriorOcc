"""Combine disjoint seed cohorts, retaining paired differences and scene sensitivity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.report_priorocc_joint import score_folder, write
from tools.eval.decompose_priorocc_iou import report

NAMES = ('Real_v86_surface','Real_v90_early')
SEEDS = (0,1,2,3)
METHOD = 'fixed_flux'


def summarize(rows):
    index = {}
    for row in rows:
        key = row['model'],row['seed'],row['scene']
        if row['method']!=METHOD or key in index:
            raise ValueError('Duplicate or mismatched paired observation')
        index[key] = row
    groups = sorted({r['scene'] for r in rows})
    if 'all' not in groups or {k[:2] for k in index}!={(m,s) for m in NAMES for s in SEEDS}:
        raise ValueError('Need complete paired seed cohorts')
    metrics = [k for k in rows[0] if k not in ('run','model','method','seed','scene')]
    individual,summary = [],[]
    for scene in groups:
        for key in metrics:
            if not all((m,s,scene) in index for m in NAMES for s in SEEDS):
                raise ValueError('Missing seed within scene')
            a,b = [np.array([index[m,s,scene][key] for s in SEEDS]) for m in NAMES]
            delta = b-a
            for s in SEEDS:
                individual.append(dict(scene=scene,metric=key,seed=s,base=a[s],early=b[s],delta=delta[s]))
            summary.append(dict(scene=scene,metric=key,base=a.mean(),early=b.mean(),delta=delta.mean(),
                                paired_sd=delta.std(ddof=1),min_delta=delta.min(),max_delta=delta.max(),
                                positive=int((delta>0).sum())))
    return individual,summary


def run(args):
    reference,counts,rows = {},{},[]
    calibrations = set()
    for seeds,roots in [((0,1),args.original),((2,3),args.replication)]:
        for name,root in zip(NAMES,roots):
            for seed in seeds:
                meta = json.loads((root/f'{name}_{seed}.json').read_text())
                if (meta['model']!=name or meta['ego']!='acceleration' or meta['epochs']!=8 or
                        meta['samples']!=2048 or METHOD not in meta['routes']):
                    raise ValueError('Method or training budget differs')
                calibrations.add(meta['calibration'])
            pooled = {}
            for row in score_folder(root,reference,True,matrices=pooled,seeds=seeds):
                if row['method']==METHOD:
                    rows.append(row)
            for (run,method,s,k),cm in pooled.items():
                if method==METHOD:
                    counts[name,method,s,k] = cm
    if len(calibrations)!=1:
        raise ValueError('Calibration or supervision changed')
    deltas,summary = summarize(rows)
    classes = list(report(counts,(NAMES[0],METHOD),(NAMES[1],METHOD),SEEDS))
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/'paired.csv',summary)
    write(args.out/'differences.csv',deltas)
    write(args.out/'classes.csv',classes)
    for row in summary:
        if row['scene']=='all' and row['metric'] in ('miou3d','miou4d'):
            print(row)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,nargs=2,
                   default=[Path('experiment_reports')/k for k in ('v86_surface','v90_early')])
    p.add_argument('--replication',type=Path,nargs=2,
                   default=[Path('experiment_reports')/k for k in ('v93_base','v93_early')])
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
