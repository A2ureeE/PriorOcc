"""Diagnose supervision coverage on the training scenes only."""
from argparse import ArgumentParser
from pathlib import Path
from functools import lru_cache
import sys
import csv
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from projects.priorocc31 import sampling as plan, sequence as inputs, model
from tools.eval import audit_v280 as check
from projects.priorocc31 import paired as clusters
MODES = ('uniform','paired')


def collect(ds,seed):
    # No validation annotations needed.
    if ds.split!='train':
        raise ValueError('Training statistics only')
    @lru_cache(maxsize=6)
    def frame(i):
        return plan.population(*ds.read(i))

    full = np.zeros((len(MODES),5,18,6),dtype=np.int64)
    err = {k:0. for k in MODES}
    for j in ds.anchors:
        rngs = [np.random.default_rng(np.random.SeedSequence([299,seed,j])) for _ in MODES]
        uniform = []
        for h,count in enumerate(inputs.DRAW):
            p = frame(j+h)
            target = np.bincount(p.label,minlength=18)
            for i,(mode,rng) in enumerate(zip(MODES,rngs)):
                chosen,w = plan.select(p,count,rng,mode) if mode=='uniform' else clusters.select(p,count,rng)
                if len(np.unique(chosen))!=count:
                    raise ValueError('Duplicate position')
                if mode=='uniform':
                    uniform.append(p.ids[chosen]+h*plan.NATIVE)
                c = p.label[chosen]
                pairs = plan.paired(p,chosen)
                n = np.bincount(c,minlength=18)
                corrected = np.bincount(c,weights=w,minlength=18)*len(p.ids)/count
                err[mode] = max(err[mode],float(np.max(np.abs(corrected-target))))
                if mode!='uniform':
                    np.testing.assert_allclose(corrected,target,atol=1.e-7,rtol=1.e-9)
                mixed = np.bincount(c[p.border[chosen]!=0],minlength=18)
                paired = np.bincount(c[pairs],minlength=18)
                full[i,h] += np.stack((target,n,mixed,paired,target>0,(target>0)&(n==0)),1).astype(np.int64)
        if j==ds.anchors[0] or j==ds.anchors[-1]:
            same,_ = inputs.training_points(ds.read,j,seed)
            np.testing.assert_array_equal(np.concatenate(uniform),same.numpy())
    return full,err


def rows(table):
    for i,arm in enumerate(MODES):
        for part,time in [('now',slice(0,1)),('future',slice(1,None))]:
            for category,r in enumerate(table[i,time].sum(0)):
                label = check.classes.CATEGORIES[category] if category<17 else 'free'
                yield dict(model=arm,time=part,category=label,visible=r[0],sampled=r[1],
                           boundary=r[2],paired=r[3],available=r[4],missed=r[5])


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--root',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--seed',type=int,default=327)
    args = a.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ds,_ = inputs.splits(args.root,'v1.0-mini')
    tally,errors = collect(ds,args.seed)
    report = list(rows(tally))
    args.out.mkdir(parents=True)
    with (args.out/'coverage.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=report[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(report)
    paths = [Path(k) for k in (__file__,inputs.__file__,plan.__file__,clusters.__file__,check.classes.__file__)]
    meta = dict(seed=args.seed,train=ds.identity,anchors=len(ds.anchors),draw=inputs.DRAW,max_errors=errors,
                inputs={p.resolve().relative_to(Path.cwd()).as_posix():model.digest(p) for p in paths},
                table=model.digest(args.out/'coverage.csv'))
    (args.out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(errors,flush=True)
