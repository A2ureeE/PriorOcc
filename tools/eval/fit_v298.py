"""Use training transitions to balance staying, entering and vacating the same site."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v297 as prior, sample_v297 as samples, stream_v293 as online, compare_v291 as old

law,fit,ref,field = samples.law,old.fit,old.ref,old.field
digest,require,x,t = old.digest,old.require,old.x,old.t
ROOT = Path('experiment_reports/v298_fit')
SIZE,BATCH,EPOCHS = 4096,8,10


setup,descriptors,observe = prior.setup,prior.descriptors,prior.observe
head_digest,read = prior.head_digest,prior.read


def files():
    return {**prior.files(),str(Path(__file__)):digest(Path(__file__))}


def events(old_cls,new_cls):
    if old_cls.shape!=new_cls.shape or old_cls.ndim!=1:
        raise ValueError('Mismatched observations')
    visible = (old_cls<18)&(new_cls<18)
    a = np.isin(old_cls,law.MOBILE)&visible
    b = np.isin(new_cls,law.MOBILE)&visible
    new = b&(old_cls!=new_cls)
    released = a&(old_cls!=new_cls)
    same = a&(old_cls==new_cls)
    rest = ~(new|released|same)
    masks = np.stack([new,released,same,rest],1).astype('f')
    return masks/masks.sum(1,keepdims=True)


def categories(sel,data,gt,j,allowed):
    """No path from this function into the predictor; training weights only."""
    k,site,_,_,y = sel
    seen = np.full_like(y,255)
    for h in range(5):
        ids = k==h
        if not ids.any():
            continue
        past = j if h else j-1
        if past not in allowed or j+h not in allowed:
            raise ValueError('A held label entered training')
        index = data.ids[past]
        label,visible = gt[0][index].numpy(),gt[1][index].numpy()
        original = np.where(visible&(label<18),label,255).astype('u1')
        pose = np.eye(4)
        for step in range(past+1,j+h+1):
            pose = data.geometry['prev2cur'][step,1]@pose
        aligned = ref.fc.warp(original,ref.fc.planar(pose),fill=255)
        seen[ids] = aligned.ravel()[site[ids]]
    return events(seen,y)


def balance(masks,batches):
    sizes = [len(b.label) for b in batches]
    z = torch.cat([b.label for b in batches])
    price = torch.bincount(z,minlength=18).float().clamp_min(1.).rsqrt()
    w = masks*price[z,None]
    weight = w/w.sum(0,keepdim=True).clamp_min(1.e-9)
    total = weight.sum(-1)
    return (total/total.mean()).split(sizes)


def risk(semantic,joint,label,price):
    foreground = joint[:,:17].amax(1)
    free = joint[:,17]
    occupancy = torch.where(label==17,free,foreground)/(free+foreground).clamp_min(1.e-10)
    cls = law.normalize(semantic).gather(1,label.clamp_max(16)[:,None]).squeeze(1)
    loss = -(occupancy.clamp_min(1.e-10).log()+(label!=17)*cls.clamp_min(1.e-10).log())
    return (price*loss).mean()


@torch.no_grad()
def cache(net,images,data,gt,train,hold,fold,history,smoke):
    view,heads = setup(net,train,hold,fold)
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    checks = []
    packs = [[] for _ in heads]
    at,units = [],[]
    allowed = set(train)
    for step in plan:
        j = step.index
        if step.cold:
            previous = last = None
        if j not in data.anchors and j+1 not in data.anchors:
            continue
        raw,cue = view(*x.c.frame(images,j))
        obs = observe(raw,cue)
        now = [mod.volume(raw,cue,2) for _,mod in heads]
        if j in data.anchors:
            require(last is not None and history[str(j)]['token']==data.geometry['tokens'][j],
                    'No matching history')
            links = old.hist.load('train',j,history)
            plans = [old.move.prepare(track,'split',bool(i)) for i,track in enumerate(links)]
            maps = old.route.trajectory(step.pose,200,200,now[0].device)
            features = descriptors(links,obs,last,data.geometry,j)
            sel = samples.gather(step,maps.cpu().numpy(),plans,np.random.default_rng(297+j),SIZE)
            if len(sel[0]):
                at.append(j)
                units.append(categories(sel,data,gt,j,allowed))
                for s,(cfg,_) in enumerate(heads):
                    seq = (now[s],previous[s])
                    pack = samples.compile_batch(sel,plans,features,seq)
                    if len(at)<=2 or j%40==0:
                        checks.append(samples.verify(pack,sel,plans,seq,cfg,old.route,maps))
                    packs[s].append(pack)
        previous,last = now,obs
        if smoke and len(at)>=4:
            break
    require(at and len(checks)>=2 and set(at)<=set(train) and not set(at)&set(hold),'Empty or leaked samples')
    order = np.random.default_rng(297).permutation(len(at))
    batches = [[samples.glue([a[i] for i in order[j:j+BATCH]]) for j in range(0,len(at),BATCH)]
               for a in packs]
    mask = torch.from_numpy(np.concatenate([units[i] for i in order])).cuda()
    shares = balance(mask,batches[0])
    return batches,heads,shares,dict(indices=at,checked=checks,sites=sum(len(b.time) for b in batches[0]),
                                     exposure=mask.sum(0).tolist(),edge_count=sum(len(b.dest) for b in batches[0]))


def optimize(data,config,arm,seed,epochs,shares):
    keys = law.ARMS[arm]
    w = torch.nn.Parameter(data[0].x.new_zeros(len(keys)))
    index = torch.tensor(keys,device=w.device)
    train = [v._replace(x=v.x.index_select(1,index)) for v in data]
    freq = torch.bincount(torch.cat([d.label for d in train]),minlength=18).float()
    opt = torch.optim.AdamW([w],lr=.08,weight_decay=.005,fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=len(train)*epochs)
    rng = np.random.default_rng(297+seed)
    loss = []
    for ep in range(epochs):
        values = []
        for j in rng.permutation(len(train)):
            b = train[j]
            opt.zero_grad(set_to_none=True)
            r = law.probabilities(b.r,b.x,w)
            result = law.move(b,r)
            prediction = law.scores(result,b.time,config)
            cost = risk(*prediction,b.label,shares[j])
            cost.backward()
            grad = torch.nn.utils.clip_grad_norm_([w],2.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            values.append(torch.stack([cost.detach(),grad,r.detach().mean(),b.r.mean()]))
        loss.append(torch.stack(values).mean(0).tolist())
    require(loss[0][1]>0 and torch.isfinite(w).all(),'No gradients')
    return dict(weight=w.detach().tolist(),history=loss,counts=freq.long().tolist(),seed=seed)


def run(args):
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    groups = x.outer.grouping(data)
    images = field.control.prev.select(data,'pyramid')
    history = old.hist.read('train')
    source = net.signature['checkpoint']
    for fold in args.folds:
        start = monotonic()
        train,hold = fit.fits.split(data,groups,fold)
        keys = []
        for arm in args.arms:
            if args.resume and (args.out/arm/str(fold)/'record.json').exists():
                read(arm,fold,train,hold,source,inputs,args.out)
            else:
                keys.append(arm)
        if not keys:
            continue
        batches,heads,shares,stats = cache(net,images,data,gt,train,hold,fold,history,args.smoke)
        print('cache',fold,len(stats['indices']),stats['sites'],stats['checked'][0],
              round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        for arm in keys:
            before = monotonic()
            results = [optimize(batch,head[0],arm,seed,1 if args.smoke else EPOCHS,shares)
                       for seed,head,batch in zip(t.SEEDS,heads,batches)]
            elapsed = monotonic()-before
            print(fold,arm,round(elapsed,2),results[0]['history'][-1],flush=True)
            if args.smoke:
                continue
            record = dict(train=train,hold=hold,inputs=inputs,arm=arm,fold=fold,source=source,
                          head=head_digest(fold),runs=results,stats=stats,epochs=EPOCHS,
                          batch=BATCH,sample=SIZE,seconds=elapsed)
            control = json.loads((prior.ROOT/arm/str(fold)/'record.json').read_text())
            require(control['stats']['indices']==stats['indices'] and control['stats']['sites']==stats['sites']
                    and all(a['counts']==b['counts'] for a,b in zip(control['runs'],results)),
                    'Training observations changed from v29.7')
            path = args.out/arm/str(fold)
            path.mkdir(parents=True)
            (path/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del batches,heads
        gc.collect()
        torch.cuda.empty_cache()
    require(inputs==files(),'Changed code or training population')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--arms',nargs='+',choices=law.ARMS,default=list(law.ARMS))
    p.add_argument('--folds',nargs='+',type=int,choices=[0,1,2,3,-1],default=[0,1,2,3,-1])
    run(p.parse_args())
