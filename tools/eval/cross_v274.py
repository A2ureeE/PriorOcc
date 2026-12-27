"""Refit history and read out all 0.4 m voxels with shape-aware 2D evidence."""
from pathlib import Path
import json
import sys
import time
import gc
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v273 as trials, refine_v274 as fine
x,t,control = trials.x,trials.x.t,trials.control
require,digest,bank = trials.require,trials.digest,trials.bank
ARMS = ('repeat-original-center','transport-original-center','occupied-original-center',
        'classwise-original-center','opposite-original-center','flip-original-center',
        'height-original-center','uniform-original-center','shift-original-center',
        'transport-original-presence','transport-paired-center','transport-paired-presence')


class View:
    factor = 1
    def __init__(self,model,prior,method,field):
        require(method in fine.METHODS and field in ('original','paired'),'Unknown study')
        self.view = control.View(model,prior,'blind',field,True)
        self.method,self.check = method,None

    def __call__(self,image,k,e):
        raw,coarse = self.view(image,k,e)
        plain = raw.softmax(-1)
        dense = fine.render(plain,coarse,self.method)
        if self.check is None:
            grouped = fine.group(dense[...,:17].float())
            actual = grouped.square().mean(1)
            target = coarse[:,:17].float().square()
            if self.method=='uniform':
                target = target.mean(1,keepdim=True)
            elif self.method=='shift':
                target = target.view(100,100,8,17).roll(50,1).view(-1,17)
            difference = (actual-target).abs().max()
            require(torch.isfinite(dense).all() and difference<.003,'Unexpected half-precision mass error')
            self.check = dict(half_max=float(difference),rms=float(grouped.std(1).square().mean().sqrt()))
        return raw,dense


class Evidence:
    """Training and inference read the same dense observation."""
    def __init__(self,model):
        self.mod,self.mode = model,model.mode
        require(self.mode=='only_prior','Matched readout only')

    def volume(self,raw,trace,factor):
        require(trace.shape==(200,200,16,20) and factor==2,'Unexpected cell grid')
        return self.mod(raw.softmax(-1),trace).half().contiguous()


@torch.no_grad()
def samples(obs,train,plan):
    n = sum(row.maps is not None for row in plan)
    shape = (n,5,t.train.SAMPLES)
    values = {s:(torch.empty(*shape,4,38,dtype=torch.float16),torch.empty(*shape,dtype=torch.long))
              for s in t.SEEDS}
    at = 0
    prev = None
    for row in plan:
        if row.cold:
            prev = None
        current,trace = obs(*x.c.frame(train,row.index))
        if row.maps is not None:
            require(prev is not None and row.index in train.anchors,'Illegal history')
            maps = row.maps.long().cuda()
            for s in t.SEEDS:
                ids,y = row.samples[s]
                ids = ids.cuda()
                vote = t.w.selected_votes(current[None],prev[None],maps[None],ids[None])
                source = fine.gather(trace,old,maps,ids)
                values[s][0][at].copy_(torch.cat([vote.half(),source],-1))
                values[s][1][at].copy_(y)
            at += 1
        prev,old = current,trace
    require(at==n and at>0,'Missing training samples')
    return values


def fitted(obs,train,plan):
    rows = samples(obs,train,plan)
    heads,records = {},{}
    for s in t.SEEDS:
        tag = 'only_prior'+str(s)
        (h,m),records[tag] = x.v.fit(rows.pop(s),s,'only_prior',False)
        heads[tag] = (h,Evidence(m))
    return heads,records


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms) and
            len(set(args.folds))==len(args.folds),'New comparison only')
    model = x.backbone(args.source)
    d,pack = x.f.labels.open_train()
    data = control.prev.select(d,'pyramid')
    gt = t.train.score_targets(pack,d.ids)
    folds = x.outer.grouping(d)
    paths = [Path(__file__),Path(fine.__file__),Path(trials.__file__)]
    files = {**trials.source_files(),**{str(p):digest(p) for p in paths}}
    for fold in args.folds:
        train,hold = x.outer.split(d,folds,fold)
        target = x.subset(d,gt,hold)
        plan = bank.prepare_train(d,x.subset(d,gt,train),train,t.SEEDS)
        check = bank.prepare_eval(d,target,hold)
        for arm in args.arms:
            method,field,kind = arm.split('-')
            start = time.monotonic()
            prior = trials.previous.fitted.load(kind,fold,train,hold)
            obs = View(model,prior,method,field)
            heads,record = fitted(obs,data,plan)
            fit = time.monotonic()-start
            names,tally = bank.score(obs,data,check,heads,verify=target)
            meta = dict(source=model.signature['checkpoint'],arm=arm,inputs=files,seeds=t.SEEDS,
                        average_positions=False,prior=kind,epoch=6,fit=fit,elapsed=time.monotonic()-start,
                        budgets=obs.check)
            if arm==ARMS[0]:
                meta['replay_error'] = trials.replay(names,tally,fold)
            x.save(args.out/arm/str(fold),d,fold,train,hold,names,tally,record,meta)
            print(fold,arm,round(fit,2),round(meta['elapsed'],2),flush=True)
            gc.collect()


if __name__=='__main__':
    main(trials.parse(ARMS))
