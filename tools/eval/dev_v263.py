"""Replay on the four original development scenes, with identical fitted heads."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import companion_v263 as companion, project_v259 as lift
x,require,digest = lift.x,lift.require,lift.digest
MODES = ('same','blind','blindflip','blindnear','coupled','uncoupled','matched',
         'within','shuffle','reverse','negate')
BASE = Path('experiment_reports/v245/only_prior')


def distribute(mat,mode):
    if mode=='same':
        return mat.original
    weights = x.o.flatten(mat.p)*mat.physical
    plan = companion.pair(weights,mat.z.softmax(1),x.o.flatten(mat.x),lift.VIEW,mode).allocation
    residual = x.t.space.pool(mat.sites,x.o.images(plan.amount,mat.p.shape),x.o.images(plan.vector,mat.x.shape))
    return mat.original+residual*mat.scale[:,None,None,None]


class View:
    factor = 2
    def __init__(self,model,prior,arm):
        self.model,self.prior,self.arm = model,prior,arm

    def __call__(self,image,k,e):
        mat = lift.obtain(self.model,self.prior,image,k,e)
        grid = distribute(mat,self.arm)
        return self.model.spatial(grid)[0],mat.field


def readout(model,path=BASE):
    old = json.loads((path/'results.json').read_text())
    origin = old['provenance']
    require(not old['smoke'] and old['counts']==digest(path/'counts.npz')
            and old['camera']==digest(x.t.cache.REPORT) and origin['arm']=='only_prior'
            and origin['origin']=='geometry' and origin['factor']==2
            and origin['source']==model.signature['checkpoint'],'Different head or projection')
    for name,sha in origin['sources'].items():
        require(digest(Path(name))==sha,'Changed input '+name)
    heads = {int(seed):x.v.restore(meta['config']) for seed,meta in old['training'].items()}
    return heads,old


def save(out,model,origin,training,metrics,checks,start,source,mode,kind):
    meta = dict(origin=origin,arm=mode,factor=2,geometry='lidar',source=model.signature['checkpoint'],
                sources=source,action=kind)
    res = dict(provenance=meta,training=training,smoke=False,camera=digest(x.t.cache.REPORT),
               metrics=metrics,checks=checks,counts=digest(out/'counts.npz'),seconds=time.monotonic()-start)
    (out/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(mode,round(res['seconds'],1),
          *[round(np.mean([metrics['fitted'+str(s)][k] for s in x.t.SEEDS]),4)
            for k in ('now','future_mean','two_seconds')],flush=True)


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'New interventions only')
    model,frozen = x.c.models(args.source)
    data,gt = x.c.observations()
    dev = data['test']
    heads,old = readout(model)
    prior = x.f.load(0).cuda().eval().requires_grad_(False)
    paths = [Path(m.__file__) for m in (x,companion,companion.d,lift,x.t.space,x.tr,x.v)]
    paths += [Path(__file__),BASE/'counts.npz',BASE/'results.json']
    inputs = {**old['provenance']['sources'],**{str(path):digest(path) for path in paths}}
    for mode in args.arms:
        start = time.monotonic()
        target = args.out/mode
        obs = View(model,prior,mode)
        metrics,checks = x.v.evaluate(target,obs,dev,gt['test'],heads,frozen,False)
        if mode=='same':
            for s in x.t.SEEDS:
                key = 'fitted'+str(s)
                for stat in ('now','future_mean','two_seconds'):
                    require(abs(metrics[key][stat]-old['metrics'][key][stat])<.015,'Self replay diverged')
        save(target,model,str(BASE),old['training'],metrics,checks,start,inputs,mode,'replay')
        gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=MODES,default=MODES)
    main(p.parse_args())
