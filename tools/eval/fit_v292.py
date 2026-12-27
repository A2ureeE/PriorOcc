"""Fit a common class-to-appearance map through the frozen M1 spatial net.

Training-only software. Exactly one scene split and one set of draws is
used for every intervention within a fold. No held labels enter either
the optimizer or the fold-specific input scale.
"""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import gc
import json
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import transport_v292 as layer, refit_v291 as prev

field,x,t,student = layer.field,prev.x,prev.t,prev.fits
digest,require = prev.digest,prev.require
ROOT = Path('experiment_reports/v292_fit')
EPOCHS,COUNT,BATCH = 4,8192,2


def sources():
    files = [Path(__file__),Path(layer.__file__),Path(t.space.__file__),Path(t.cache.ref.__file__),
             Path(x.joint.q.__file__),Path(x.c.quick.__file__)]
    return {**prev.inputs(),**{str(k):digest(k) for k in files}}


def stamps(fold):
    return {k:digest(student.ROOT/k/str(fold)/'record.json') for k in layer.STUDENTS}


def images_for(fold,data,groups):
    train,hold = student.split(data,groups,fold)
    require(data.name=='train' and len(train)+len(hold)==242 and not set(train)&set(hold),
            'Changed training protocol')
    students = {k:field.load(k,fold,train,hold) for k in layer.STUDENTS}
    return train,hold,students


def positions(y,mask,j,seed,epochs=EPOCHS,count=COUNT):
    """Uniform visible samples. The same random draws for all learners."""
    valid = np.flatnonzero((mask&(y<18)).reshape(-1).numpy())
    if len(valid)<count:
        raise ValueError('Truncated camera mask')
    rng = np.random.default_rng(np.random.SeedSequence([292,j,seed]))
    take = torch.from_numpy(np.stack([rng.choice(valid,count,False) for _ in range(epochs)])).long()
    return take,y.reshape(-1)[take].long()


def statistics(logits,y):
    p = logits.detach().double().softmax(-1).view(-1,18)
    label = y.flatten()
    table = torch.zeros(18,18,device=y.device,dtype=torch.float64).index_add_(0,label,p)
    return table


def prices(table):
    """Differential of foreground mean soft IoU at the training reference."""
    hit = table.diag()[:17]
    seen = table.sum(1)[:17]
    union = table.sum(0)[:17]+seen-hit
    live = seen>0.
    ok = live.double()*table.sum()/(union.clamp_min(1.e-15)*live.sum().clamp_min(1))
    bad = -ok*hit/union.clamp_min(1.e-15)
    return torch.where(torch.eye(18,device=ok.device,dtype=torch.bool)[:,:17],ok,bad)


def loss(z,y,price):
    p = z.softmax(-1)
    return -(p[...,:17]*price[y]).sum(-1).mean()


def geometry_check(net,old,frame,chart,ids):
    mat,sensors = field.decompose(net,old,*frame)
    original = field.visual.distribute(mat,'blind')
    torch.testing.assert_close(sensors.direction,chart.camera.direction)
    torch.testing.assert_close(sensors.p,chart.camera.p)
    error = (original-chart.grid).norm()/original.norm().clamp_min(1.e-15)
    require(error<.0001,'Inconsistent visual reference')
    r = chart.support
    xyz = sensors.site[r.rows,r.bins]
    require(torch.equal(xyz//16%200*200+xyz//3200,r.column),'Transposed projection')
    ref = net.spatial(chart.grid)[0].reshape(-1,18)[ids]
    new = layer.sparse_spatial(net,chart.grid,ids[None])[0]
    torch.testing.assert_close(ref,new,atol=.0005,rtol=.0005)
    return dict(grid=float((original-chart.grid).abs().max()),head=float((new-ref).abs().max()),relative=float(error),
                sites=int(len(xyz)))


class Cache:
    @torch.no_grad()
    def __init__(self,net,images,plan,targets,students,old,arms,seed):
        n = len(plan)
        self.grid = torch.empty(n,64,200,200,dtype=torch.float16)
        self.design = {k:torch.empty(n,40000,17,dtype=torch.float16) for k in arms}
        self.take,self.y = [torch.empty(n,EPOCHS,COUNT,dtype=torch.long) for _ in range(2)]
        table = torch.zeros(18,18,device='cuda',dtype=torch.float64)
        norm = torch.zeros(1+len(arms),device='cuda',dtype=torch.float64)
        labels,masks = targets
        require(set(labels)==set(masks)=={images.ids[k] for k in plan},'Leaked labels')
        for index,j in enumerate(plan):
            frame = x.c.frame(images,j)
            chart = layer.prepare(net,*frame)
            values = layer.designs(students,chart,arms,check=(index==0))
            i = images.ids[j]
            take,y = positions(labels[i],masks[i],j,seed)
            self.take[index],self.y[index] = take,y
            ids = take[0].cuda()
            if not index:
                self.check = geometry_check(net,old,frame,chart,ids)
            raw = layer.sparse_spatial(net,chart.grid,ids[None])
            table += statistics(raw,y[0].cuda())
            norm += torch.stack([chart.grid.square().sum()/64]+[values[k].square().sum() for k in arms])
            self.grid[index].copy_(chart.grid[0])
            for k in arms:
                self.design[k][index].copy_(values[k])
        require(torch.isfinite(norm).all() and norm.min()>0 and abs(table.sum().item()-n*COUNT)<1.e-4,
                'Invalid fold statistics')
        self.table = table.cpu().numpy()
        self.price = prices(table).float()
        self.scale = dict(zip(arms,(norm[0]/norm[1:]).sqrt().tolist()))
        self.steps = [t.train.batches(list(range(n)),seed,ep,BATCH) for ep in range(EPOCHS)]


def fit(cache,net,key):
    w = torch.nn.Parameter(torch.zeros(17,64,device='cuda'))
    opt = torch.optim.AdamW([w],lr=.004,weight_decay=.005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,cache.steps)))
    factor = cache.scale[key]
    history = []
    for ep,groups in enumerate(cache.steps):
        records = []
        for batch in groups:
            indices = torch.tensor(batch,dtype=torch.long)
            grid = cache.grid.index_select(0,indices).cuda().float()
            view = cache.design[key].index_select(0,indices).cuda().float()
            pos = cache.take[indices,ep].cuda()
            label = cache.y[indices,ep].cuda()
            opt.zero_grad(set_to_none=True)
            updated = layer.write(grid,view,factor*w)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = layer.sparse_spatial(net,updated,pos)
            objective = loss(pred,label,cache.price)
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_([w],2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            residual = (updated.detach()-grid).square().sum()
            records.append(torch.stack([objective.detach(),grad,residual,grid.square().sum()]))
        avg,gn,delta,base = torch.stack(records).mean(0).tolist()
        history.append(dict(objective=avg,gradient=gn,relative=(delta/base)**.5))
    require(history[0]['gradient']>0 and w.grad is not None and torch.isfinite(w).all(),
            'Missing spatial gradients')
    return (w.detach()*factor).cpu().numpy(),history


def save(root,net,cache,key,train,hold,fold,seed,files):
    dst = root/key/str(fold)
    require(not dst.exists(),'Fit exists')
    start = monotonic()
    weight,history = fit(cache,net,key)
    dst.mkdir(parents=True)
    path = dst/'weights.npz'
    np.savez_compressed(path,weight=weight,table=cache.table)
    record = dict(arm=key,fold=fold,seed=seed,train=train,hold=hold,epochs=EPOCHS,samples=COUNT,batch=BATCH,
                  inputs=files,prior=stamps(fold),source=net.signature['checkpoint'],hash=digest(path),
                  parameters=int(weight.size),history=history,scale=cache.scale[key],check=cache.check,
                  seconds=monotonic()-start)
    (dst/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(fold,key,round(record['seconds'],2),round(history[-1]['relative'],5),flush=True)


def load(key,fold,train,hold,source,inputs,out=ROOT,device='cuda'):
    path = out/key/str(fold)
    info = json.loads((path/'record.json').read_text())
    require(info['train']==train and info['hold']==hold and info['fold']==fold and info['arm']==key
            and info['inputs']==inputs and info['source']==source and info['prior']==stamps(fold)
            and info['epochs']==EPOCHS and info['samples']==COUNT and info['batch']==BATCH
            and info['parameters']==1088 and info['hash']==digest(path/'weights.npz'),'Changed appearance')
    with np.load(path/'weights.npz',allow_pickle=False) as f:
        w = torch.from_numpy(f['weight'])
    require(w.shape==(17,64) and torch.isfinite(w).all(),'Corrupted spatial map')
    return w.to(device)


def main(args):
    files = sources()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    groups = x.outer.grouping(data)
    images = field.control.prev.select(data,'pyramid')
    for fold in args.folds:
        start = monotonic()
        train,hold,students = images_for(fold,data,groups)
        keys = []
        for arm in args.arms:
            if args.resume and (args.out/arm/str(fold)/'record.json').exists():
                load(arm,fold,train,hold,net.signature['checkpoint'],files,args.out)
                rec = json.loads((args.out/arm/str(fold)/'record.json').read_text())
                require(rec['seed']==args.seed,'Changed draw seed')
            else:
                keys.append(arm)
        if not keys:
            continue
        if args.smoke:
            train = train[:4]
            require('work_dirs' in args.out.parts,'Smoke has no scientific weights')
        targets = t.train.score_targets(pack,[data.ids[j] for j in train])
        old = field.reference(fold,*student.split(data,groups,fold))
        cache = Cache(net,images,train,targets,students,old,keys,args.seed)
        print('cache',fold,len(train),round(monotonic()-start,2),cache.check,flush=True)
        for arm in keys:
            if args.smoke:
                w,history = fit(cache,net,arm)
                print('smoke',arm,history[-1],flush=True)
                continue
            save(args.out,net,cache,arm,train,hold,fold,args.seed,files)
            load(arm,fold,train,hold,net.signature['checkpoint'],files,args.out)
        del cache,targets,students
        gc.collect()
        torch.cuda.empty_cache()
    require(files==sources(),'Changed training code')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--arms',nargs='+',choices=layer.ARMS,default=list(layer.ARMS))
    parser.add_argument('--folds',type=int,nargs='+',choices=[0,1,2,3,-1],default=[0,1,2,3,-1])
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
