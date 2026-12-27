"""Learn movement fractions from the 3D and 4D decisions, with fixed trajectories."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import sample_v297 as samples, stream_v293 as online, compare_v291 as old

law,fit,ref,field = samples.law,old.fit,old.ref,old.field
digest,require,x,t = old.digest,old.require,old.x,old.t
ROOT = Path('experiment_reports/v297_fit')
SIZE,BATCH,EPOCHS = 4096,8,10


def files():
    deps = [Path(m.__file__) for m in (law,samples,old,online,online.reference.columns,
            old.hist,old.route,old.move,old.hist.fc)]
    deps += [Path(__file__),old.hist.OUT/'train.json']
    return {**fit.inputs(),**{str(p):digest(p) for p in deps}}


def head_digest(fold):
    return digest(fit.ROOT/'legacy'/str(fold)/'record.json')


def setup(net,train,hold,fold):
    rec = fit.record('legacy',fold,train,hold,net.signature['checkpoint'],fit.inputs())
    old_prior = field.reference(fold,train,hold)
    return field.View(net,old_prior,None,'legacy'),fit.decode(rec)


def observe(raw,cue):
    packed = online.reference.columns.compact(raw.float().softmax(-1).half().contiguous())
    return law.observation(packed.cpu().numpy(),cue.cpu().numpy())


def descriptors(links,current,last,geom,j):
    pose = old.hist.fc.planar(geom['prev2cur'][j,1])
    gap = float(geom['gaps'][j,1])
    return (law.design(links[0],current,last,pose,gap,False),
            law.design(links[1],last,current,pose,gap,True))


@torch.no_grad()
def cache(net,images,data,gt,train,hold,fold,history,smoke):
    view,heads = setup(net,train,hold,fold)
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    checks = []
    packs = [[] for _ in heads]
    at = []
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
    return batches,heads,dict(indices=at,checked=checks,sites=sum(len(b.time) for b in batches[0]),
                              edge_count=sum(len(b.dest) for b in batches[0]))


def optimize(data,config,arm,seed,epochs):
    keys = law.ARMS[arm]
    w = torch.nn.Parameter(data[0].x.new_zeros(len(keys)))
    index = torch.tensor(keys,device=w.device)
    train = [v._replace(x=v.x.index_select(1,index)) for v in data]
    freq = torch.bincount(torch.cat([d.label for d in train]),minlength=18).float()
    price = freq.clamp_min(1.).rsqrt()
    price *= freq.sum()/(price*freq).sum()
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
            cost = law.risk(*prediction,b.label,price)
            cost.backward()
            grad = torch.nn.utils.clip_grad_norm_([w],2.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            values.append(torch.stack([cost.detach(),grad,r.detach().mean(),b.r.mean()]))
        loss.append(torch.stack(values).mean(0).tolist())
    require(loss[0][1]>0 and torch.isfinite(w).all(),'No gradients')
    return dict(weight=w.detach().tolist(),history=loss,counts=freq.long().tolist(),seed=seed)


def read(arm,fold,train,hold,checkpoint,code,root=ROOT):
    record = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(record['train']==train and record['hold']==hold and record['arm']==arm and
            record['fold']==fold and record['source']==checkpoint and record['inputs']==code
            and record['head']==head_digest(fold) and record['epochs']==EPOCHS
            and record['batch']==BATCH and record['sample']==SIZE,'Different training')
    weights = []
    for seed,row in zip(t.SEEDS,record['runs']):
        w = np.array(row['weight'])
        require(len(row['history'])==EPOCHS and row['seed']==seed and w.shape==(len(law.ARMS[arm]),)
                and np.isfinite(w).all() and sum(row['counts'])==record['stats']['sites'],'Bad parameters')
        weights.append(w)
    require(len(record['runs'])==len(weights)==2,'Both seeds required')
    return weights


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
        batches,heads,stats = cache(net,images,data,gt,train,hold,fold,history,args.smoke)
        print('cache',fold,len(stats['indices']),stats['sites'],stats['checked'][0],
              round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        for arm in keys:
            before = monotonic()
            results = [optimize(batch,head[0],arm,seed,1 if args.smoke else EPOCHS)
                       for seed,head,batch in zip(t.SEEDS,heads,batches)]
            elapsed = monotonic()-before
            print(fold,arm,round(elapsed,2),results[0]['history'][-1],flush=True)
            if args.smoke:
                continue
            record = dict(train=train,hold=hold,inputs=inputs,arm=arm,fold=fold,source=source,
                          head=head_digest(fold),runs=results,stats=stats,epochs=EPOCHS,
                          batch=BATCH,sample=SIZE,seconds=elapsed)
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
