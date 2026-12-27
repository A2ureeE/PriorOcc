"""Compare matched pre-lift interventions without adapting the temporal heads.

The geometry and the semantic-evidence controls use their own original
weights. Only held-out images pass through the new projection here.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import project_v259 as p, audit_v255 as audit
x,require,digest = p.x,p.require,p.digest
ROOT = Path('experiment_reports/v255/geometry')


def controls(model,fold,train,hold):
    folder = ROOT/str(fold)
    comparison,_,rec = audit.one(folder)
    require(rec['train']==train and rec['hold']==hold and rec['source']==model.signature['checkpoint']
            and list(x.t.SEEDS)==rec['seeds'],'Head previously saw this recording or different camera')
    paths = [folder/'record.json',folder/'counts.npz']
    inputs = {**rec['inputs'],**{str(path):digest(path) for path in paths}}
    return rec['training'],comparison,inputs


@torch.inference_mode()
def verify(model,prior,data,j,arms):
    frame = x.c.frame(data,j)
    mat = p.obtain(model,prior,*frame)
    values = {arm:p.lift(mat,arm,verify=True)[-1] for arm in arms}
    ref,trace = x.View(model,prior,'geometry')(*frame)
    raw = model.spatial(mat.original)[0]
    for name,a,b in [('spatial',ref,raw),('trace',trace,mat.field)]:
        delta = (a.float()-b.float()).norm()/a.float().norm().clamp_min(1.e-8)
        require(delta<1.e-4,'Original projection does not match')
        for row in values.values():
            row[name+'_error'] = float(delta)
    return values


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'Use a fresh experiment root')
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    deps = [Path(m.__file__) for m in (x,p,p.d,p.o,x.joint.q,x.t.space,audit)]+[Path(__file__)]
    programs = {str(path):digest(path) for path in deps}
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        prior = x.outer.load(fold,data,train,hold)
        training,comparison,inputs = controls(model,fold,train,hold)
        heads = {name:x.v.restore(row['config']) for name,row in training.items()}
        probes = verify(model,prior,data,hold[0],args.arms)
        if args.check:
            print(fold,json.dumps(probes),flush=True)
            continue
        for arm in args.arms:
            start = time.monotonic()
            names,counts = x.score(p.Front(model,prior,arm),data,x.subset(data,gt,hold),hold,heads)
            reference = np.stack([comparison[name] for name in names])
            delta = int(np.abs(counts-reference).sum())
            if arm=='same':
                require(delta<reference.sum()*1.e-5,'Self replay disagreement too large')
            rec = dict(arm=arm,source=model.signature['checkpoint'],seeds=list(x.t.SEEDS),
                       inputs={**programs,**inputs},elapsed=time.monotonic()-start,
                       replay_only=True,average_positions=False,first_frame=probes[arm],cm_l1=delta)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,counts,training,rec)
            print(fold,arm,round(rec['elapsed'],1),round(probes[arm]['relative'],6),delta,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arms',nargs='+',choices=p.MODES,default=p.MODES)
    parser.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args())
