"""Pedestrian error decomposition with and without historical RGB.

All deltas are paired differences in percentage points (except counts).
The interaction is delta(method) minus delta(current), with the same current
frame for both. These are separately fitted readouts that share ego motion.
Counts are marginals, not evidence that a specific cell changed its label.
"""
import argparse
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import report_priorocc_joint as joint
from tools.eval.decompose_priorocc_iou import split

METHODS = ('current','dual','flux','fixed_flux')


def item(a,b):
    v = split(a,b)
    d = b-a
    r = {k:float(v[k].mean()) for k in ('base_iou','new_iou','delta')}
    out = {'miou17_'+k:w for k,w in r.items()}
    out.update({'ped_'+k:float(values[7]) for k,values in v.items() if k!='contribution'})
    out.update(ped_tp_change=int(d[7,7]),ped_fp_free_change=int(d[17,7]),
               ped_fp_other_change=int(d[:17,7].sum()-d[7,7]),
               ped_miss_free_change=int(d[7,17]),ped_miss_other_change=int(d[7,:17].sum()-d[7,7]))
    return out


def summarize(matrices,base,trial):
    if base==trial or any((m,method,s,k) not in matrices for m in (base,trial)
                          for method in METHODS for s in (0,1) for k in range(5)):
        raise ValueError('Require distinct models and fully paired methods, seeds and frames')
    all_rows = {(method,s,k):item(matrices[base,method,s,k],matrices[trial,method,s,k])
                for method in METHODS for s in (0,1) for k in range(5)}
    for (method,s,k),r in all_rows.items():
        ref = all_rows['current',s,k]
        for name in ('ped','miou17'):
            r[name+'_history'] = r[name+'_new_iou']-ref[name+'_new_iou']
            r[name+'_teacher_history'] = r[name+'_delta']-ref[name+'_delta']
    for m in METHODS:
        for seed in (0,1,'mean'):
            for step in (0,1,2,3,4,'future'):
                sample = [all_rows[m,s,k] for s in ((0,1) if seed=='mean' else (seed,))
                          for k in (range(1,5) if step=='future' else (step,))]
                yield dict(base=base,trial=trial,method=m,seed=seed,step=step,
                           **{key:mean(row[key] for row in sample) for key in sample[0]})


def run(base,candidates,out):
    if out.exists():
        raise FileExistsError(out)
    roots = [base,*candidates]
    if len({p.name for p in roots})!=len(roots):
        raise ValueError('Duplicate method')
    ref,matrices = {},{}
    for path in roots:
        list(joint.score_folder(path,ref,matrices=matrices))
    rows = [r for p in candidates for r in summarize(matrices,base.name,p.name)]
    joint.write(out,rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('candidates',type=Path,nargs='+')
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    run(args.base,args.candidates,args.out)
