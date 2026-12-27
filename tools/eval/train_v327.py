"""Raw RGB fine tuning and exact checkpoint restores for a single PriorOcc replica."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import sequence, learning, camera, projection, model

DEFAULT = Path('experiment_reports/v321_model')
MIB = 2**20


def inputs():
    dependencies = [sequence,learning,camera,projection,model,sequence.source,sequence.source.raw,
                    learning.transport,learning.transfer,learning.columns,learning.objects,
                    learning.halo,learning.ego,learning.state,learning.route,
                    learning.sparse,learning.sparse.law,learning.sparse.samples]
    files = [Path(module.__file__) for module in dependencies]
    files.extend([Path(__file__),learning.objects.SOURCE,learning.halo.SOURCE])
    root = Path(__file__).resolve().parents[2]
    return {p.resolve().relative_to(root).as_posix():model.digest(p) for p in files}


def signature(args,train,val):
    return dict(format='priorocc31-train-1',train=train.identity,validation=val.identity,
                version=args.version,source=model.digest(args.source),package=model.digest(args.bundle/'record.json'),
                weights=model.digest(args.bundle/f'model{args.replica}.npz'),replica=args.replica,
                seed=args.seed,batch=args.batch,epochs=args.epochs,base_lr=args.lr,
                weight_decay=args.decay,policy='joint',draw=list(sequence.DRAW),
                precision='bf16',torch=str(torch.__version__),code=inputs())


def content_hash(item):
    """Digest the full state, including tensor types, shapes and optimizer hyperparameters."""
    h = hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            val = x.detach().contiguous().cpu()
            h.update(str((tuple(val.shape),str(val.dtype))).encode())
            h.update(memoryview(val.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(x,dict):
            for k in sorted(x):
                add(k)
                add(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(str((str(type(x)),len(x))).encode())
            for v in x:
                add(v)
        else:
            h.update(repr((str(type(x)),x)).encode())
    add(item)
    return h.hexdigest()


def next_batch(data,completed,cfg):
    rows = sequence.order(len(data.anchors),cfg['batch'],cfg['epochs'],cfg['seed'],completed)
    return [[int(epoch),data.anchors[i]] for epoch,i in next(rows,[])]


def save(out,net,optimizer,cfg,step,data):
    path = out/f'update-{step:07d}.pt'
    temp = path.with_suffix('.partial')
    if path.exists() or temp.exists() or path.with_suffix('.json').exists():
        raise FileExistsError(path)
    body = dict(parameters=net.state_dict(),optimizer=optimizer.state_dict(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),step=step,next_batch=next_batch(data,step,cfg))
    begin = perf_counter()
    checksum = content_hash(body)
    with temp.open('xb') as f:
        torch.save(dict(config=cfg,body=body,hash=checksum),f)
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)
    record = dict(file=path.name,bytes=path.stat().st_size,sha256=model.digest(path),state=checksum,
                  step=step,next_batch=body['next_batch'],seconds=perf_counter()-begin)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    return record


def read(path):
    info = json.loads(path.with_suffix('.json').read_text())
    if model.digest(path)!=info['sha256']:
        raise ValueError('Checkpoint file has changed')
    data = torch.load(path,map_location='cpu',weights_only=True)
    if (data['hash']!=info['state'] or content_hash(data['body'])!=data['hash']
            or data['body']['step']!=info['step'] or data['body']['next_batch']!=info['next_batch']):
        raise ValueError('State or next batch differs from the checkpoint manifest')
    return data


def restore(path,net,opt,cfg,ds):
    result = read(path)
    if cfg!=result['config']:
        raise ValueError('Configuration, source or split changed since the checkpoint')
    body = result['body']
    net.load_state_dict(body['parameters'],strict=True)
    opt.load_state_dict(body['optimizer'])
    torch.set_rng_state(body['cpu'])
    torch.cuda.set_rng_state(body['cuda'])
    restored = dict(parameters=net.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),step=body['step'],next_batch=next_batch(ds,body['step'],cfg))
    if content_hash(restored)!=result['hash']:
        raise ValueError('Optimizer, model, RNG or sample order changed during restore')
    return dict(state=result['hash'],step=body['step'],next_batch=restored['next_batch'])


def gradients(net):
    values = defaultdict(list)
    for name,p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise ValueError('Disconnected '+name)
        part = name.split('.')
        group = '.'.join(part[:3 if name.startswith('body.projection.') else 2])
        values[group].append(p.grad.detach().float().square().sum())
    norms = torch.stack([torch.stack(x).sum() for x in values.values()]).sqrt().tolist()
    if not all(np.isfinite(v) and v>0 for v in norms):
        raise ValueError(('Invalid gradients',dict(zip(values,norms))))
    return dict(zip(values,norms))


def run(args):
    if (args.out.exists() or min(args.batch,args.epochs)<1 or min(args.seed,args.steps,args.save_every,args.workers)<0
            or not 0.<args.lr<1. or not 0.<=args.decay<1.):
        raise ValueError('Need a fresh output folder and a valid optimization budget')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train,val = sequence.splits(args.root,args.version)
    ds = sequence.Clips(train,args.seed)
    cfg = signature(args,train,val)
    net = model.Network().load_bundle(args.source,args.bundle,args.replica)
    net.to('cuda',memory_format=torch.channels_last).train()
    params = list(net.parameters())
    optimizer = torch.optim.AdamW(params,lr=args.lr,weight_decay=args.decay,fused=True)
    resume = None if args.resume is None else restore(args.resume,net,optimizer,cfg,train)
    completed = 0 if resume is None else resume['step']
    total = ((len(ds)+args.batch-1)//args.batch)*args.epochs
    end = min(total,completed+args.steps) if args.steps else total
    if completed>=end:
        raise ValueError('Already complete')
    from itertools import islice
    batches = sequence.order(len(ds),args.batch,args.epochs,args.seed,completed)
    loader_rng = torch.Generator().manual_seed(args.seed)
    opts = dict(prefetch_factor=1) if args.workers else {}
    loader = DataLoader(ds,batch_sampler=islice(batches,end-completed),num_workers=args.workers,
                        pin_memory=True,generator=loader_rng,**opts)
    args.out.mkdir(parents=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    print('ready',len(ds),completed,end,'resume',resume is not None,flush=True)
    saved,rows = [],[]
    start = prior = perf_counter()
    for i,clip in enumerate(loader,completed+1):
        arrived = perf_counter()
        order = next_batch(train,i-1,cfg)
        if clip.index.tolist()!=[j for _,j in order]:
            raise ValueError('Unexpected training order after loading')
        if i==completed+1 and resume is not None and order!=resume['next_batch']:
            raise ValueError('Skipped the requested first batch')
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        checked = i==completed+1 or i==end
        geom,cls,verify = learning.objective(net,clip,checked)
        loss = geom+cls
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite joint loss')
        loss.backward()
        norms = gradients(net) if checked else None
        grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        finish = perf_counter()
        row = dict(step=i,order=order,occupancy=float(geom.detach()),semantic=float(cls.detach()),
                   gradient=float(grad),checked=verify,groups=norms,wait=arrived-prior,update=finish-arrived,
                   allocated=torch.cuda.max_memory_allocated()/MIB,reserved=torch.cuda.max_memory_reserved()/MIB)
        if i==completed+1 or i%10==0 or i==end:
            print(i,clip.index.tolist(),*(round(row[k],4) for k in ('occupancy','semantic','wait','update','allocated')),
                  flush=True)
        with (args.out/'training.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        rows.append(row)
        if i==end or (args.save_every and i%args.save_every==0):
            saved.append(save(args.out,net,optimizer,cfg,i,train))
            print('saved',saved[-1]['file'],saved[-1]['state'],flush=True)
        prior = perf_counter()

    if len(optimizer.state)!=len(params) or len(rows)!=end-completed or inputs()!=cfg['code']:
        raise RuntimeError('Incomplete training or revised code')
    report = dict(config=cfg,device=torch.cuda.get_device_name(),workers=args.workers,
                  total_steps=total,start=completed,end=end,training_clips=len(ds),
                  resumed=resume,checkpoints=saved,elapsed=perf_counter()-start,steps=rows,
                  weights=sum(p.numel() for p in params),fixed_motion=net.motion.numel(),
                  parameters=len(params),optimized=len(optimizer.state))
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--version',choices=['v1.0-mini','v1.0-trainval'],required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bundle',type=Path,default=DEFAULT)
    p.add_argument('--replica',type=int,choices=[0,1],default=0)
    p.add_argument('--seed',type=int,default=327)
    p.add_argument('--lr',type=float,default=1.e-5)
    p.add_argument('--decay',type=float,default=1.e-4)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--steps',type=int,default=0,help='Maximum additional updates in this run, or zero for the whole budget')
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',type=Path)
    run(p.parse_args())
