"""Diagnostic only. How much of the actual displacement is transverse?

Use exactly the original tracks estimated without ground truth. Compare
perfect transverse values, observed values, corresponding sign reversals
and a per-location best choice between moving and staying still. Never
use the true displacement or a diagnostic choice in the predictor.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import score_v272 as flow
require,digest = flow.require,flow.digest
OUT = Path('experiment_reports/v272_limit')
METRICS = ('distance','covered','oracle','measured','reverse','kept','quality','agree','premium','sign','closest')


def best_view(obs):
    # The bearing with the smallest forward-backward image discrepancy.
    ids = obs[:,0].astype(int)
    order = np.lexsort((obs[:,4],ids))
    k = np.unique(ids[order],return_index=True)[1]
    valid = order[k]
    table = np.full(40000,-1,np.int32)
    table[ids[valid]] = valid
    return table


def readings(obs,rows,goal,step):
    index = rows.clip(min=0)
    known = (rows>=0)
    n = obs[index,1:3].astype(float)
    vel = n@goal
    ideal = n*(vel*known)[:,None]
    travel = np.linalg.norm(goal)
    seen = n*(obs[index,3]*step*known)[:,None]
    quality = known&(obs[index,4]<1.)
    error = np.linalg.norm(seen-goal,axis=1)
    inverse = np.linalg.norm(seen+goal,axis=1)
    weight = 1./(1.+obs[index,4]**2)
    precision = np.linalg.norm(weight[:,None]*seen-goal,axis=1)
    agree = error<inverse
    return np.array([travel,known.mean(),np.linalg.norm(ideal-goal,axis=1).mean(),
                     error.mean(),inverse.mean(),np.minimum(travel,error).mean(),quality.mean(),
                     (quality&agree).mean(),precision.mean(),(known&agree).mean(),
                     np.minimum(travel,precision).mean()])


def main(args):
    require(not args.out.exists(),'Fresh results only')
    meta = flow.camera.read()
    entries,ids = flow.cohort.read()
    records = defaultdict(list)
    for j,items in sorted(entries.items()):
        packet = flow.camera.load(meta,j)
        for mode in ('cold','warm'):
            obs = packet[mode]
            table = best_view(obs)
            for r in items:
                start,n = r['source']
                ix = table[ids[start:start+n]//16]
                goal = np.array([r['dx'],r['dy']])
                values = readings(obs,ix,goal,.5*r['step'])
                require(values[2]<=values[0]+1.e-6 and np.isfinite(values).all(),'Oracle error')
                records[(r['cls'],r['kind'],mode,r['step'])].append((r,values))
    out = []
    for (c,k,m,h),entries in sorted(records.items()):
        actual = flow.score.aggregate(entries,'track')
        out.append(dict(cls=c,status=k,mode=m,step=h,tracks=len(set(x['track'] for x,_ in entries)),
                        **dict(zip(METRICS,actual))))
    args.out.mkdir(parents=True)
    flow.score.report.write(args.out/'stats.csv',out)
    sources = [Path(__file__),Path(flow.__file__),flow.camera.OUT,flow.cohort.OUT/'checks.json']
    record = dict(inputs={str(k):digest(k) for k in sources},stats=digest(args.out/'stats.csv'))
    (args.out/'checks.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
