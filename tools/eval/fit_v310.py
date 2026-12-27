"""Fit the last image layer directly through both observed origins and all five times."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from typing import NamedTuple
import sys
import json
import gc
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import signed_v310 as law, fit_v306 as base

x,t,old,joint = base.x,base.t,base.old,base.joint
require,digest,tip = base.require,base.digest,base.tip
field,channel = base.field,base.channel
ROOT = Path('experiment_reports/v310_fit')
EPOCHS = 4


class Scene(NamedTuple):
    raw: torch.Tensor
    cue: torch.Tensor
    rays: law.Stencil
    hidden: dict


class Example(NamedTuple):
    packet: object
    raw: torch.Tensor
    design: tuple
    features: tuple


def files():
    return {**base.files(),**{str(p):digest(p) for p in (Path(__file__),Path(base.__file__),Path(law.__file__))}}


stamps,setup = base.stamps,base.setup


def observe(net,frame,study,check=False,eval_mode=False):
    pupils,heads,constant,motion = study
    # The visual path uses the constant column only, never the category codes.
    pack = tip.layer.prepare(net,frame,pupils,check)
    raw = net.spatial(tip.layer.write(pack,'constant',constant))[0]
    _,cam = field.decompose(net,channel.layer.channels.trained.occupancy.model_defs.NoPrior(),*frame)
    plan = law.rays(cam)
    keys = sorted(set(law.HIDDEN.values())-({'shift'} if not eval_mode else set()))
    h = {k:law.hidden(cam,pupils,k) for k in keys}
    if not eval_mode:
        h = {k:value.half().cpu() for k,value in h.items()}
    return Scene(raw,pack.cue,plan,h)


@torch.no_grad()
def example(pack,plans,sel,maps,heads,verify,learner):
    data = [(obs.raw,{'height':obs.cue}) for obs in pack]
    if verify:
        original,checks = base.example(data,plans,sel,maps,heads,True)
        window,raw = original.packet,original.raw
    else:
        window = tip.compile_window(sel,plans)
        raw = torch.stack([obs.raw.reshape(-1,18)[loc.cuda()].float().softmax(-1)
                           for obs,loc in zip(pack,window.positions)]).cpu()
        checks = None
    parts = []
    for obs,loc in zip(pack,window.positions):
        ids = x.tr.compact(loc.cuda(),2)
        sub = law.restrict(obs.rays,ids)
        parts.append(law.to_cpu(sub))
        if verify:
            code = learner.net[-1](obs.hidden['height'].cuda().float())
            for mean in (False,True):
                direct = law.accumulate(code,obs.rays,mean)[ids]
                limited = law.accumulate(code,law.cuda(parts[-1]),mean)
                torch.testing.assert_close(limited,direct,atol=2.e-5,rtol=1.e-5)
                key = 'mean' if mean else 'joint'
                checks[key] = max(checks.get(key,0.),float((limited-direct).abs().max()))
    return Example(window,raw,tuple(parts),tuple(v.hidden for v in pack)),checks


@torch.no_grad()
def build(net,images,data,gt,train,hold,fold,smoke):
    study = setup(net,train,hold,fold)
    _,heads,_,motion = study
    memory = joint.Memory()
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    records,checks = {},[]
    prev = None
    for step in plan:
        j = step.index
        now = observe(net,x.c.frame(images,j),study,step.cold)
        tracks = memory.observe(now.raw,data,step,motion,False)
        if j in data.anchors:
            require(not step.cold and prev is not None and tracks[1] is not None,'No linked observations')
            maps = old.route.trajectory(step.pose,200,200,now[0].device)
            draw = tip.sample(step,0)
            for seed in t.SEEDS:
                pair = tracks[seed+1]
                plans = [old.move.prepare(track,'split',bool(i)) for i,track in enumerate(pair)]
                sel = tip.gather(draw,maps.cpu().numpy(),plans)
                item,stats = example([now,prev],plans,sel,maps,heads[seed],len(records)<2 or j%80==0,study[0]['height'])
                records[j,seed] = item
                if stats is not None:
                    checks.append(stats)
        prev = now
        if smoke and len(records)>=8:
            break
    indices = sorted({j for j,s in records})
    require(indices and checks and len(records)==2*len(indices),'Missing supervision')
    require(smoke or set(indices)==set(train)&data.anchors,'Incomplete anchors')
    y = torch.cat([records[j,0].packet.y for j in indices])
    counts = y.bincount(minlength=18)
    cost = counts.clamp_min(1).float().rsqrt()
    cost[-1] = 0.
    cost *= len(y)/(cost*counts).sum()
    return records,[cfg for cfg,mod in heads],cost.cuda(),dict(anchors=indices,counts=counts.tolist(),checks=checks)


def loss_on_class(logit,packet,cost):
    n = len(packet.y)
    at = packet.address[0,n:2*n]
    # The second address block is the local, unwarped column. The first
    # half of the draw is the present, all of it sampled from the mask.
    take = torch.arange(n//2,device=at.device)
    y = packet.y[take]
    p = logit[0,at[take]].log_softmax(1).gather(1,y.clamp_max(16)[:,None])
    return -(cost[y]*p[:,0]).mean()


def fit_arm(arm,records,heads,cost,epochs):
    update = law.layer().cuda()
    params = list(update.parameters())
    rng = np.random.default_rng(299)
    indices = sorted({j for j,s in records})
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=len(indices)*epochs)
    history = []
    key = law.HIDDEN[arm]
    for epoch in range(epochs):
        rows = []
        for j in rng.permutation(indices):
            seed = (epoch+j)%2
            entry = records[j,seed]
            packet = channel.base.cuda(entry.packet)
            raw = entry.raw.cuda()
            signs = torch.stack([law.accumulate(update(h[key].cuda().float()),law.cuda(plan),arm=='mean')
                                 for h,plan in zip(entry.features,entry.design)])
            obs = law.add(raw,signs)
            result = base.output(obs,packet,heads[seed])
            occ,cls = tip.train_loss(*result,packet.y,cost)
            loss = occ+cls
            if arm=='classify':
                loss = loss+.5*loss_on_class(signs,packet,cost)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            rows.append(torch.stack((occ.detach(),cls.detach(),norm,signs.detach().square().mean())))
        a,b,c,d = torch.stack(rows).mean(0).tolist()
        history.append(dict(occupancy=a,semantic=b,gradient=c,rms=d**.5))
    require(history[0]['gradient']>0. and all(p.isfinite().all() for p in params),'Failed learning')
    return dict(history=history),{k:p.detach().cpu().numpy() for k,p in update.named_parameters()}


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    folder = root/arm/str(fold)
    data = json.loads((folder/'record.json').read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==stamps(fold) and
            data['epochs']==EPOCHS and data['size']==tip.N and len(data['fit']['history'])==EPOCHS and
            data['output']==digest(folder/'layer.npz'),'Changed fit or recording')
    update = law.layer()
    with np.load(folder/'layer.npz',allow_pickle=False) as f:
        state = {k:torch.from_numpy(f[k]) for k in f.files}
        update.load_state_dict(state,strict=True)
    require(all(p.isfinite().all() for p in update.parameters()),'Nonfinite student')
    return update.eval().cuda().requires_grad_(False)


def main(args):
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    images = field.control.prev.select(data,'pyramid')
    source = net.signature['checkpoint']
    for fold in args.folds:
        start = monotonic()
        train,hold = old.fit.fits.split(data,folds,fold)
        arms = []
        for arm in args.arms:
            if (args.out/arm/str(fold)/'record.json').exists() and args.resume:
                read(arm,fold,train,hold,source,inputs,args.out)
            else:
                arms.append(arm)
        if not arms:
            continue
        records,heads,cost,stats = build(net,images,data,gt,train,hold,fold,args.smoke)
        print('cache',fold,len(records),stats['checks'][0],round(monotonic()-start,2),flush=True)
        for arm in arms:
            tic = monotonic()
            row,weights = fit_arm(arm,records,heads,cost,2 if args.smoke else EPOCHS)
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row['history'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            np.savez_compressed(out/'layer.npz',**weights)
            meta = dict(output=digest(out/'layer.npz'),arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
                        epochs=EPOCHS,size=tip.N,inputs=inputs,source=source,prior=stamps(fold))
            (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del records
        gc.collect()
        torch.cuda.empty_cache()
    require(files()==inputs,'Changed training sources')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--folds',nargs='+',type=int,choices=[-1,0,1,2,3],default=[0,1,2,3,-1])
    p.add_argument('--arms',nargs='+',choices=law.ARMS,default=list(law.ARMS))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    main(p.parse_args())
