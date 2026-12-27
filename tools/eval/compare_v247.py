"""Cross the same observation update with different visual integration rules."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v245 as v, compare_v244 as ctx

f,c,t,tr = v.f,v.c,v.t,v.tr
require,digest = c.require,c.digest
ORIGINS = dict(v.source.ORIGINS,other='v244/pixel_other',soft='v244/pixel_soft')


class Observe(v.Observe):
    def __init__(self,model,origin,mode,factor):
        if origin in v.source.ORIGINS:
            super().__init__(model,origin,mode,factor)
        else:
            self.front = ctx.Front(model,ORIGINS[origin].split('/')[-1])
            self.model,self.mode,self.factor = model,mode,factor
            self.prior = self.front.prior


def run(model,frozen,data,gt,root,arm,smoke):
    start = time.monotonic()
    origin,mode,d = arm.split('-')
    require(origin in ORIGINS and mode in tr.MODES and int(d) in (1,2,4,8),'Unknown treatment')
    out = root/arm
    folder = Path('experiment_reports')/ORIGINS[origin]
    original = json.loads((folder/'results.json').read_text())
    require(original['provenance']['source']==model.signature['checkpoint'] and not original['smoke'],
            'Incomplete control or mismatched checkpoint')
    obs = Observe(model,origin,mode,int(d))
    bank = v.sample(obs,data['train'],gt['train'],smoke)
    heads,training = {},{}
    for s in t.SEEDS:
        heads[s],training[s] = v.fit(bank.pop(s),s,mode,smoke)
    seconds = time.monotonic()-start
    metrics,checks = v.evaluate(out,obs,data['test'],gt['test'],heads,frozen,smoke)
    with np.load(folder/'counts.npz',allow_pickle=False) as prev, np.load(out/'counts.npz',allow_pickle=False) as new:
        reference = prev['cm'][list(prev['modes']).index('static'),new['positions']]
        delta = np.abs(new['cm'][0]-reference).sum()/(2*reference.sum())
        require(delta<1.e-4,'Spatial scores changed')
        checks['static'] = float(delta)
    files = [Path(x.__file__) for x in (v,tr,c,v.source,t,v.o,f,ctx)]+[f.REPORT,Path(__file__),folder/'results.json']
    meta = dict(origin=origin,arm=mode,factor=int(d),geometry='lidar',
                source=model.signature['checkpoint'],sources={str(p):digest(p) for p in files})
    res = dict(provenance=meta,training=training,smoke=smoke,camera=digest(t.cache.REPORT),
               metrics=metrics,checks=checks,counts=digest(out/'counts.npz'),fit_seconds=seconds,
               seconds=time.monotonic()-start)
    (out/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(arm,round(res['seconds'],1),*[round(np.mean([metrics['fitted'+str(s)][k] for s in t.SEEDS]),4)
          for k in ('now','future_mean','two_seconds')],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'Fresh runs required')
    model,frozen = c.models(args.source)
    data,gt = c.observations()
    for name in args.arms:
        run(model,frozen,data,gt,args.out,name,args.smoke)
        gc.collect()
