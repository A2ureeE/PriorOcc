"""Does the aligned train-only image teacher help at epoch one or six?

Replay the same end-to-end 3D and four-step evaluation as v25.5, replacing
only the image-prior weights. Every local weight and image summary is
trained without the held-out recording. No static position table here.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import gc
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v255 as x, warm_v256 as warm
outer,t,f,v = x.outer,x.t,x.f,x.v
require,digest = x.require,x.digest


def decode(arm):
    current,kind,ep = arm.split('-')
    require(current in ('adaptive','inverse','geometry') and kind in warm.MODES and ep in ('1','3','6'),
            'Unexpected input or an historical position lookup')
    return current,kind,int(ep)


def compare(old,new):
    require(old.keys()==new.keys(),'Different state keys')
    for key,ten in old.items():
        np.testing.assert_array_equal(ten.detach().cpu().numpy(),new[key].detach().cpu().numpy())


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'Fresh comparison required')
    model = x.backbone(args.source)
    data,pack = f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    folds = outer.grouping(data)
    deps = [Path(m.__file__) for m in (x,outer,v,x.c,t,f,x.tr,x.dyn,x.joint,x.geo,warm)]
    deps += [Path(__file__),outer.REPORT,warm.OUT/'summary.json']
    programs = {str(path):digest(path) for path in deps}
    for fold in range(4):
        train,hold = outer.split(data,folds,fold)
        baseline = outer.load(fold,data,train,hold,'cpu')
        equivalent = warm.load('self',fold,train,hold,6,'cpu')
        compare(baseline.state_dict(),equivalent.state_dict())
        for arm in args.arms:
            start = time.monotonic()
            proj,kind,ep = decode(arm)
            prior = warm.load(kind,fold,train,hold,ep)
            obs = x.View(model,prior,proj)
            heads,training = x.fit(obs,data,x.subset(data,gt,train),train,x.t.SEEDS,modes=('only_prior',))
            names,counts = x.score(obs,data,x.subset(data,gt,hold),hold,heads)
            rec = dict(arm=arm,source=model.signature['checkpoint'],seeds=t.SEEDS,inputs=programs,
                       average_positions=False,elapsed=time.monotonic()-start,teacher=kind,epoch=ep)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,counts,training,rec)
            print(fold,arm,round(rec['elapsed'],1),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    main(p.parse_args())
