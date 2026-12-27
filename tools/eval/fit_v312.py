"""Refit temporal decisions on the actual causal, transported and recurrent observations."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import choice_v312 as law, fit_v306 as base, memory_v307 as state

x,t,old,joint = base.x,base.t,base.old,base.joint
require,digest,tip = base.require,base.digest,base.tip
field,channel,engine = base.field,base.channel,joint.engine
ROOT = Path('experiment_reports/v312_fit')
EPOCHS = 6
COUNT = 2048


def files():
    items = [Path(__file__),*(Path(v.__file__) for v in (base,law,state,t.train,t.fp,t.w,t.fp.tr))]
    return {**base.files(),**{str(p):digest(p) for p in items}}


stamps,setup = base.stamps,base.setup


def packet(now,prev,cue,step,maps,pair):
    if step.cold:
        require(pair is None,'Cold frame motion')
        return now,now,None,None
    first,second = None,None
    if pair is not None:
        first,second = engine.sparse.transfer(now,pair[0]),engine.sparse.transfer(prev,pair[1],True)
    saved = state.update(now,prev,cue,maps[0,1],second)
    return saved,prev,first,second


def new_bank(length,count):
    size = (length,5,count)
    return dict(labels=torch.empty(*size,dtype=torch.long),
                **{key:torch.empty(*size,4,18,dtype=torch.float16) for key in ('raw','refit')},
                **{key:torch.empty(*size,2,17,dtype=torch.float16) for key in base.KINDS})


@torch.no_grad()
def build(net,images,data,gt,train,hold,fold,smoke):
    study = setup(net,train,hold,fold)
    _,heads,_,motion = study
    history = joint.Memory()
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    length = 6 if smoke else len(set(train)&data.anchors)
    count = 512 if smoke else COUNT
    banks = {s:new_bank(length,count) for s in t.SEEDS}
    memory = {}
    labels,masks = gt
    stats,anchors = [],[]
    for step in plan:
        j = step.index
        anchor = j in data.anchors
        if step.cold:
            memory.clear()
        raw,cues = base.observe(net,x.c.frame(images,j),study,step.cold)
        tracks = history.observe(raw,data,step,motion,False)
        maps = old.route.trajectory(step.pose,200,200,raw.device)
        if anchor:
            require(not step.cold and tracks[1] is not None,'No motion before anchor')
            i = data.ids[j]
            n = len(anchors)
            anchors.append(j)
        for seed,(cfg,adjust) in enumerate(heads):
            bank = banks[seed]
            if anchor:
                ids,y = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,seed)
                ids = ids[:,:count].contiguous().cuda()
                bank['labels'][n].copy_(y[:,:count])
                for k in base.KINDS:
                    bank[k][n].copy_(law.hints(cues[k],maps,ids))
            for tag,now in [('raw',raw.float().softmax(-1).half().contiguous()),
                            ('refit',adjust.volume(raw,cues['height'],2))]:
                saved,prev,first,second = packet(now,memory.get((seed,tag)),cues['height'],step,maps,tracks[seed+1])
                memory[seed,tag] = saved
                if anchor:
                    votes = law.rows(now,prev,maps,first,second,ids)
                    bank[tag][n].copy_(votes)
                    if n==0 or n%60==0:
                        live = old.route.predict(prev,now,maps,cfg,first,second)
                        k = torch.arange(5,device=ids.device)[:,None].expand_as(ids)
                        ref = tip.law.decide(*tip.law.scores(votes.view(-1,4,18),k.flatten(),cfg)).view_as(ids)
                        actual = live.view(5,-1).gather(1,ids)
                        diff = int((ref!=actual).sum())
                        require(diff<=1,'Changed selected transport votes')
                        stats.append(dict(j=j,tag=tag,seed=seed,diff=diff,sites=ids.numel()))
        if len(anchors)==length:
            break
    require(len(anchors)==length and stats,'Missing anchors')
    require(smoke or set(anchors)==set(train)&data.anchors,'Unexpected optimization support')
    return banks,dict(anchors=anchors,checks=stats,
                      counts=[b['labels'].reshape(-1).bincount(minlength=18).tolist() for b in banks.values()])


def fit_arm(arm,bank,seed,smoke):
    votes = bank['refit' if arm=='refit' else 'raw'].cuda()
    labels = bank['labels'].cuda()
    prior = bank[law.SOURCES[arm]].cuda() if arm in law.SOURCES else None
    legacy = arm in law.LEGACY
    if legacy:
        obj = t.fp.PathHead('flux')
        obj.occupancy = t.fp.PathHead('dual')
    else:
        obj = law.Choice(arm)
    obj.cuda()
    params = list(obj.parameters())
    opt = torch.optim.AdamW(params,lr=.025,weight_decay=1.e-4,fused=True)
    rounds = [t.train.batches(list(range(len(votes))),seed,i) for i in range(2 if smoke else EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,rounds)))
    losses = []
    for batches in rounds:
        values = []
        for batch in batches:
            at = torch.tensor(batch,device='cuda')
            v = votes.index_select(0,at).transpose(0,1).reshape(5,-1,4,18)
            y = labels.index_select(0,at)
            if legacy:
                loss = t.w.temporal_loss(obj,v,y)
            else:
                z = prior.index_select(0,at).transpose(0,1).reshape(5,-1,2,17) if prior is not None else None
                output = obj(v,z)
                loss = law.objective(output,y.transpose(0,1).reshape(5,-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(torch.stack((loss.detach(),norm)))
        value,norm = torch.stack(values).mean(0).tolist()
        losses.append(dict(loss=value,norm=norm))
    require(losses[0]['norm']>0. and all(q.isfinite().all() for q in params),'No learning')
    return dict(losses=losses,weights={k:p.detach().tolist() for k,p in obj.named_parameters()},
                size=sum(p.numel() for p in params if p.requires_grad))


def restore(arm,result,device='cuda'):
    if arm in law.LEGACY:
        obj = t.fp.PathHead('flux')
        obj.occupancy = t.fp.PathHead('dual')
    else:
        obj = law.Choice(arm)
    params = dict(obj.named_parameters())
    require(params.keys()==result['weights'].keys(),'Unexpected readout')
    with torch.no_grad():
        for k,v in result['weights'].items():
            w = torch.tensor(v)
            require(params[k].shape==w.shape and w.isfinite().all(),'Damaged readout')
            params[k].copy_(w)
    return obj.eval().requires_grad_(False).to(device)


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    data = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==stamps(fold) and
            data['epochs']==EPOCHS and data['size']==COUNT and len(data['fit'])==2 and
            all(len(r['losses'])==EPOCHS for r in data['fit']),'Changed training procedure')
    return [restore(arm,r) for r in data['fit']]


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
        banks,stats = build(net,images,data,gt,train,hold,fold,args.smoke)
        print('cache',fold,len(stats['anchors']),stats['checks'][0],round(monotonic()-start,2),flush=True)
        for arm in arms:
            tic = monotonic()
            row = [fit_arm(arm,banks[s],s,args.smoke) for s in t.SEEDS]
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row[0]['losses'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            meta = dict(arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
                        epochs=EPOCHS,size=COUNT,inputs=inputs,source=source,prior=stamps(fold))
            (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del banks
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
