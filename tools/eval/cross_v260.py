"""Match 2D cold starts with full 3D and four future forecasts.

No absolute-pixel table, previous log statistics, teacher inference or
future pose inputs. The optional bias-corrected MLP is a training-time
check of how changing the class costs affects evidence calibration.
"""
from argparse import ArgumentParser
from pathlib import Path
import gc
import sys
import time
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import project_v259 as front, priority_v258 as balance
x,warm = front.x,balance.warm
require,digest = x.require,x.digest


def decode(arm):
    view,kind,ep = arm.split('-')
    require(view in (*front.MODES,'inverse','adaptive') and
            kind in (*warm.MODES,*balance.MODES,'adjust') and ep in ('1','3','6'),'Unknown variant')
    return view,kind,int(ep)


@torch.no_grad()
def adjust_cost(net,weight):
    """Undo a constant multiplicative loss weight in the *prior's own* bias."""
    bias = net.net[-1].bias[:17]
    costs = torch.as_tensor(weight,dtype=bias.dtype,device=bias.device)
    require(costs.shape==bias.shape and torch.isfinite(costs).all() and costs.min()>0,'Invalid class weights')
    bias.sub_(costs.log()-costs.log().mean())
    return net


def load(kind,fold,train,hold,ep,device='cuda'):
    if kind in warm.MODES:
        return warm.load(kind,fold,train,hold,ep,device)
    tag = 'balanced' if kind=='adjust' else kind
    rec = json.loads((balance.OUT/'summary.json').read_text())
    require(rec['training_only'] and rec['inputs']['priority_v258.py']==digest(Path(balance.__file__)),
            'Unverified training')
    net = warm.load(tag,fold,train,hold,ep,device,work=balance.ROOT,out=balance.OUT)
    if kind=='adjust':
        adjust_cost(net,rec['folds'][tag][str(fold)]['stats']['balance'])
    return net


def observe(model,prior,view):
    if view in ('inverse','adaptive'):
        return x.View(model,prior,view)
    return front.Front(model,prior,view)


def input_files():
    deps = [Path(m.__file__) for m in (front,front.d,front.o,x,x.outer,x.v,x.c,x.t,x.f,x.tr,x.dyn,
                                      x.joint,x.joint.q,x.geo,x.t.space,warm,balance)]
    deps += [Path(__file__),x.outer.REPORT,warm.OUT/'summary.json',balance.OUT/'summary.json']
    return {str(path):digest(path) for path in deps}


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'Fresh run required')
    for name in args.arms:
        decode(name)
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    programs = input_files()
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        for arm in args.arms:
            start = time.monotonic()
            view,kind,epoch = decode(arm)
            prior = load(kind,fold,train,hold,epoch)
            obs = observe(model,prior,view)
            heads,training = x.fit(obs,data,x.subset(data,gt,train),train,x.t.SEEDS,modes=('only_prior',))
            names,counts = x.score(obs,data,x.subset(data,gt,hold),hold,heads)
            rec = dict(arm=arm,source=model.signature['checkpoint'],seeds=x.t.SEEDS,inputs=programs,
                       average_positions=False,elapsed=time.monotonic()-start,prior=kind,epoch=epoch)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,counts,training,rec)
            print(fold,arm,round(rec['elapsed'],1),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    main(p.parse_args())
