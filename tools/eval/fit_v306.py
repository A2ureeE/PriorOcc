"""A common readout for all classes and forecast steps, learned from occupied AND empty sites."""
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
from tools.eval import odds_v306 as law, compare_v305 as joint, fit_v304 as channel

x,t,old,fit = joint.x,joint.t,joint.old,joint.fit
require,digest,tip = joint.require,joint.digest,law.tip
field = channel.layer.field
ROOT = Path('experiment_reports/v306_fit')
EPOCHS = 4
KINDS = ('height','displaced','clear','roll')


class Example(NamedTuple):
    packet: object
    raw: torch.Tensor
    fields: dict


def files():
    paths = [Path(m.__file__) for m in (joint,joint.halo,joint.temporal,joint.visual,law)]
    paths.extend([Path(__file__),joint.halo.SOURCE,joint.engine.fast.SOURCE])
    return {**channel.files(),**fit.files(),**{str(p):digest(p) for p in paths}}


def stamps(fold):
    paths = [old.fit.fits.ROOT/key/str(fold)/'record.json' for key in KINDS]
    paths += [fit.ROOT/'motion'/str(fold)/'record.json']
    return {**channel.stamps(fold),**{str(p):digest(p) for p in paths}}


def setup(net,train,hold,fold):
    pupils,heads,constant = channel.setup(net,train,hold,fold)
    for k in ('clear','roll'):
        pupils[k] = field.load(k,fold,train,hold)
    motion = fit.read('motion',fold,train,hold,net.signature['checkpoint'],fit.files(),fit.ROOT)
    return pupils,heads,constant,motion


def observe(net,frame,study,check=False,extra=False):
    pupils,heads,constant,motion = study
    pack = tip.layer.prepare(net,frame,pupils,check)
    raw = net.spatial(tip.layer.write(pack,'constant',constant))[0]
    cues = {'height':pack.cue}
    mat,cam = field.decompose(net,channel.layer.channels.trained.occupancy.model_defs.NoPrior(),*frame)
    for key in KINDS[1:]:
        cues[key] = field.trace(key,mat,cam,pupils[key],check)
    if extra:
        for key in ('height_image','height_reverse','height_mean'):
            cues[key] = field.trace(key,mat,cam,pupils['height'],check)
    if check:
        torch.testing.assert_close(cues['height'],field.trace('height',mat,cam,pupils['height']),
                                   atol=.001,rtol=.001)
    return raw,cues


def gather(images,positions):
    rows = []
    values = {k:[] for k in images[0][1]}
    for (raw,cues),loc in zip(images,positions):
        pos = loc.to(raw.device)
        rows.append(raw.reshape(-1,18)[pos].float().softmax(-1))
        index = x.tr.compact(pos,2)
        for key,h in cues.items():
            values[key].append(h[index,:17])
    return torch.stack(rows),{k:torch.stack(v) for k,v in values.items()}


def output(obs,packet,cfg):
    samples = tip.select(obs,packet)
    votes = tip.law.move(samples,packet.r)
    return tip.law.scores(votes,packet.time,cfg)


@torch.no_grad()
def example(pack,plans,sel,maps,heads,verify):
    window = tip.compile_window(sel,plans)
    raw,cues = gather(pack,window.positions)
    if verify:
        cfg,mod = heads
        calibrated = [mod.volume(r,h['height'],2) for r,h in pack]
        ref = tip.samples.compile_batch(sel,plans,[np.zeros((len(p.fraction),1),'f') for p in plans],calibrated)
        result = tip.samples.verify(ref,sel,plans,calibrated,cfg,old.route,maps)
        p = mod(raw,torch.nn.functional.pad(cues['height'],(0,3)))
        sparse = output(p.half(),channel.base.cuda(window),cfg)
        match = tip.law.scores(tip.law.move(ref,ref.r),ref.time,cfg)
        gap = int((tip.law.decide(*sparse)!=tip.law.decide(*match)).sum())
        require(gap<3,'Final prediction mismatch')
        result['unrolled'] = gap
    else:
        result = None
    return Example(window,raw.cpu(),{k:v.cpu() for k,v in cues.items()}),result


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
        tracks = memory.observe(now[0],data,step,motion,False)
        if j in data.anchors:
            require(not step.cold and prev is not None and tracks[1] is not None,'No linked observations')
            maps = old.route.trajectory(step.pose,200,200,now[0].device)
            draw = tip.sample(step,0)
            for seed in t.SEEDS:
                pair = tracks[seed+1]
                plans = [old.move.prepare(track,'split',bool(i)) for i,track in enumerate(pair)]
                sel = tip.gather(draw,maps.cpu().numpy(),plans)
                item,stats = example([now,prev],plans,sel,maps,heads[seed],len(records)<2 or j%80==0)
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


def fit_arm(arm,records,heads,cost,epochs):
    update = law.Update(arm).cuda()
    params = list(update.parameters())
    require(len(params)==1 and params[0].numel()==24,'Budget changed')
    rng = np.random.default_rng(299)
    indices = sorted({j for j,s in records})
    opt = torch.optim.AdamW(params,lr=.025,weight_decay=.005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=len(indices)*epochs)
    history = []
    key = law.STUDENT.get(arm,'height')
    by_iou = arm in ('iou','iou_wrong')
    stat = None
    for epoch in range(epochs):
        rows = []
        scores = []
        for j in rng.permutation(indices):
            seed = (epoch+j)%2
            entry = records[j,seed]
            packet = channel.base.cuda(entry.packet)
            obs = update(entry.raw.cuda(),entry.fields[key].cuda())
            result = output(obs,packet,heads[seed])
            prob = law.belief(*result)
            y = packet.y
            totals = law.summarize(prob.detach(),y)
            scores.append(totals)
            occ,cls = tip.train_loss(*result,y,cost)
            # Warm up from an identical cross-entropy epoch. Prior epoch
            # statistics are training-only and shared over all five times.
            loss = occ+cls
            if by_iou and stat is not None:
                loss = law.influence(prob,y,stat)*len(indices)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            rows.append(torch.stack((occ.detach(),cls.detach(),norm)))
        stat = torch.stack(scores).sum(0)
        present = stat[0]>0
        value = (stat[1,present]/stat[2,present]).mean().item()
        a,b,c = torch.stack(rows).mean(0).tolist()
        history.append(dict(occupancy=a,semantic=b,gradient=c,soft=value))
    require(history[0]['gradient']>0. and torch.isfinite(params[0]).all(),'Failed training')
    return dict(weight=params[0].detach().tolist(),history=history)


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    path = root/arm/str(fold)/'record.json'
    data = json.loads(path.read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==stamps(fold) and
            data['epochs']==EPOCHS and data['size']==tip.N and len(data['fit']['history'])==EPOCHS,
            'Wrong readout or held-out recording')
    update = law.Update(arm)
    w = torch.tensor(data['fit']['weight'])
    require(w.shape==(6,4) and w.isfinite().all(),'Unexpected readout')
    with torch.no_grad():
        next(update.parameters()).copy_(w)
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
            row = fit_arm(arm,records,heads,cost,2 if args.smoke else EPOCHS)
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row['history'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            meta = dict(arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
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
