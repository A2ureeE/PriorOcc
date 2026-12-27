"""Re-fit across recordings with semantics in the pre-BEV appearance path."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import gc
import time
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v267 as previous, repair_v273 as repair
control,bank,x,require,digest = previous.control,previous.bank,previous.x,previous.require,previous.digest
lift = control.visual.lift
BASE = Path('experiment_reports/v264/blind-original-pyramid')
ARMS = ('blind-original-center','keep-original-center','wrong-original-center','flat-original-center',
        'other-original-center','opposite-original-center','donor-original-center','keep-joint-center',
        'keep-independent-center','keep-reverse-center','blind-joint-center','donor-joint-center',
        'keep-joint-presence')


def source_files():
    src = [Path(__file__),Path(repair.__file__),Path(repair.d.__file__),BASE/'0/record.json']
    return {**previous.input_files(),**{str(p):digest(p) for p in src}}


def replay(names,tally,fold,base=BASE):
    folder = base/str(fold)
    record = json.loads((folder/'record.json').read_text())
    require(digest(folder/'counts.npz')==record['counts'],'Mismatched control')
    with np.load(folder/'counts.npz',allow_pickle=False) as v:
        require(v['modes'].tolist()==names,'Different modes')
        cm = v['cm']
    require(np.array_equal(cm.sum(-1),tally.sum(-1)),'Different mask')
    err = np.abs(cm-tally).sum()/cm.sum()
    require(err<.001,'Did not recover the unconditioned visual projection')
    return float(err)


def verify(mat,plan,delta):
    i,j = torch.where(mat.physical)
    joint = plan.joint(i,j)
    pooled = joint.new_zeros(plan.classes.shape).index_add_(0,i,joint)
    target = plan.classes*plan.weights.sum(1,keepdim=True)
    xy = delta.sum((2,3)).abs().max()/mat.original.abs().sum((2,3)).max().clamp_min(1.e-9)
    errors = dict(ray=plan.amount.sum(1).abs().max(),depth=(joint.sum(1)-plan.weights[i,j]).abs().max(),
                  category=(pooled-target).abs().max(),negative=(-joint).clamp_min(0.).max(),image=xy)
    require(all(float(e)<1.e-5 for e in errors.values()),'Budget changed')
    return {k:float(v) for k,v in errors.items()}


def project(mat,method,mode,check=False):
    w = x.o.flatten(mat.p)*mat.physical
    plan = repair.split(w,mat.z.softmax(1),x.o.flatten(mat.x),lift.VIEW,method)
    residual = x.t.space.pool(mat.sites,x.o.images(plan.amount,mat.p.shape),x.o.images(plan.vector,mat.x.shape))
    delta = residual*mat.scale[:,None,None,None]
    semantic = plan if mode=='original' else repair.order(plan,mode)
    cue = mat.field if mode=='original' else lift.new_trace(semantic,mat)
    result = verify(mat,semantic,delta) if check else None
    return mat.original+delta,cue,result


class View:
    factor = 2

    def __init__(self,model,prior,style,mode):
        require(style in repair.STYLE and mode in ('original','joint','independent','reverse')
                and (style!='wrong' or mode=='original'),'Unavailable intervention')
        self.model,self.prior,self.style,self.mode = model,prior,style,mode
        self.checks = None

    def __call__(self,image,k,e):
        if image.ndim!=5:
            raise ValueError('Need the same shared image layers')
        base,source = control.prev.separate(image)
        def prior(_,xyz):
            return self.prior(source,xyz)
        mat = lift.obtain(self.model,prior,base,k,e)
        grid,cue,checks = project(mat,self.style,self.mode,self.checks is None)
        if checks is not None:
            self.checks = checks
        return self.model.spatial(grid)[0],cue


def run(args,make_view,sources,reference_arm=None,baseline=BASE):
    require(not args.out.exists() and len(args.arms)==len(set(args.arms)) and
            len(args.folds)==len(set(args.folds)),'New experiment only')
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    current = control.prev.select(data,'pyramid')
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        target = x.subset(data,gt,hold)
        sample = bank.prepare_train(data,x.subset(data,gt,train),train,x.t.SEEDS)
        check = bank.prepare_eval(data,target,hold)
        for arm in args.arms:
            start = time.monotonic()
            style,mode,kind = arm.split('-')
            prior = previous.fitted.load(kind,fold,train,hold)
            obs = make_view(model,prior,style,mode)
            heads,training = bank.fit(obs,current,sample)
            elapsed = time.monotonic()-start
            names,tally = bank.score(obs,current,check,heads,verify=target)
            meta = dict(source=model.signature['checkpoint'],arm=arm,inputs=sources,seeds=x.t.SEEDS,
                        average_positions=False,prior=kind,epoch=6,fit=elapsed,elapsed=time.monotonic()-start,
                        budgets=obs.checks)
            if arm==reference_arm:
                meta['replay_error'] = replay(names,tally,fold,baseline)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,tally,training,meta)
            print(fold,arm,round(elapsed,2),round(meta['elapsed'],2),flush=True)
            gc.collect()


def parse(arms):
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--folds',type=int,nargs='+',choices=range(4),default=list(range(4)))
    p.add_argument('--arms',nargs='+',default=arms,choices=arms)
    return p.parse_args()


if __name__=='__main__':
    run(parse(ARMS),View,source_files(),ARMS[0])
