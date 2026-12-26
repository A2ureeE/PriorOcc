"""Verify a real process boundary for the RGB two-frame 3D and 4D optimizer.

No validation inputs are sampled. A producer saves its cursor before the next
update and executes that update for reference. Only after it exits, a new
process rebuilds the loader and optimizer, restores and repeats that update.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_priorocc_window as w


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def cache_digest(path):
    """Bind a restart to the manifest, segmentation cache and class centres."""
    path = Path(path)
    if path.name in ('v101_inputs.json','v101_rgb.json'):
        # Image training explicitly drops all cached features.
        info = json.loads(path.read_text())
        return dict(manifest=digest(path),**{key:digest(path.parent/info[key])
                                            for key in ('cache','teacher') if key in info})
    if path.name != 'v98_inputs.json':
        return digest(path)
    items = json.loads(path.read_text())
    return dict(manifest=digest(path), **{key:digest(path.parent/items[key])
                                          for key in ('cache','layout')})


def next_batch(plan,cursor,batch):
    if cursor<0 or batch<1 or cursor%batch or cursor+batch>len(plan):
        raise ValueError('Invalid window cursor or incomplete batch')
    return plan[cursor:cursor+batch]


def relative(reference,actual):
    if not reference or len(reference)!=len(actual):
        raise ValueError('Incomplete saved state')
    se = norm = worst = 0.
    for old,new in zip(reference,actual):
        if old.shape!=new.shape or old.dtype!=new.dtype:
            raise ValueError('Incompatible tensor')
        diff = new.detach().cpu().double()-old.double()
        se += diff.square().sum().item()
        norm += old.double().square().sum().item()
        worst = max(worst,diff.abs().max().item())
    return dict(relative_l2=(se/max(norm,1.e-30))**.5,max_abs=worst)


def state(modules):
    enc,net,head,opt,params = modules
    return dict(parameters=[p.detach().cpu() for p in params],
                running=[b.detach().cpu() for m in (enc,net,head) for b in m.buffers()],
                **{name:[opt.state[p][name].detach().cpu() for p in params]
                   for name in ('exp_avg','exp_avg_sq','step')})


def worker(args):
    args.recompute = True
    args.warmup,args.windows = args.batch*2,args.batch
    data,modules,scenes,order,offline,variant = w.prepare(args)
    if bool(offline) != (variant in w.bench.PNG_STUDENTS+w.bench.SCALE_TEACHER):
        raise ValueError('Cache does not match the prior requirements of the candidate')
    blocks,opt = modules[:3],modules[3]
    ckpt = args.temp/'checkpoint.pt'
    ref = args.temp/'reference.pt'
    protocol = dict(variant=variant,mode=args.mode,batch=args.batch,samples=args.samples,
                    objective=args.objective, **w.semantic_protocol(variant),
                    cache=cache_digest(args.cache),backbone=digest(args.backbone),scenes=sorted(set(scenes)),
                    order=order,torch=str(torch.__version__),device=torch.cuda.get_device_name())
    if args.worker=='save':
        for j in range(0,args.warmup,args.batch):
            w.step(args,next_batch(order,j,args.batch),data,modules)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        torch.save(dict(models=[m.state_dict() for m in blocks],optimizer=opt.state_dict(),
                        cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),cursor=args.warmup,
                        protocol=protocol),ckpt)
        duration = time.perf_counter()-tick
        row = w.step(args,next_batch(order,args.warmup,args.batch),data,modules)
        torch.save(dict(pid=os.getpid(),row=row,state=state(modules),saved_s=duration,
                        sha256=digest(ckpt)),ref)
        return
    source = torch.load(ref,map_location='cpu',weights_only=True)
    if digest(ckpt)!=source['sha256']:
        raise ValueError('Restart snapshot differs from producer record')
    tick = time.perf_counter()
    snapshot = torch.load(ckpt,map_location='cpu',weights_only=True)
    if snapshot['protocol']!=protocol or len(snapshot['models'])!=len(blocks):
        raise ValueError('Training inputs, architecture, or data order changed')
    for m,weights in zip(blocks,snapshot['models']):
        m.load_state_dict(weights,strict=True)
    opt.load_state_dict(snapshot['optimizer'])
    torch.set_rng_state(snapshot['cpu'])
    torch.cuda.set_rng_state(snapshot['cuda'])
    torch.cuda.synchronize()
    loaded = time.perf_counter()-tick
    cursor = snapshot['cursor']
    del snapshot
    row = w.step(args,next_batch(order,cursor,args.batch),data,modules)
    actual = state(modules)
    errors = {k:relative(source['state'][k],actual[k]) for k in actual}
    steps = sorted(set(int(s.item()) for s in actual['step']))
    report = dict(producer=source['pid'],consumer=os.getpid(),bytes=ckpt.stat().st_size,
                  save_s=source['saved_s'],restore_s=loaded,cursor=cursor,steps=steps,
                  inputs=protocol,direct=source['row'],replayed=row,errors=errors)
    print(json.dumps(errors),flush=True)
    with args.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    if (source['pid']==os.getpid() or source['row']['anchors']!=row['anchors'] or
            source['row']['prior_augmentations']!=row['prior_augmentations'] or
            steps!=[cursor//args.batch+1] or abs(row['loss']-source['row']['loss'])>1.e-3 or
            errors['parameters']['relative_l2']>1.e-5 or errors['step']['max_abs']!=0):
        raise ValueError('Restart discrepancy, inspect report')


def main(args):
    if args.worker:
        return worker(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        for mode in ('save','load'):
            subprocess.run([sys.executable,*sys.argv,'--worker',mode,'--temp',tmp],check=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',choices=w.WINDOW_STUDENTS,default='Real_v90_early')
    p.add_argument('--mode',choices=['surface_4d','pillar_4d','fixed_4d'],default='fixed_4d')
    p.add_argument('--objective',choices=('independent','locked','joint'),default='independent')
    p.add_argument('--batch',type=int,choices=(1,2,4),default=2)
    p.add_argument('--samples',type=int,default=2048)
    p.add_argument('--cache',type=Path,default=Path('work_dirs/v85_geometry.pt'))
    p.add_argument('--backbone',type=Path,default=w.images.source.CKPT_PATH)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worker',choices=['save','load'],help=argparse.SUPPRESS)
    p.add_argument('--temp',type=Path,help=argparse.SUPPRESS)
    main(p.parse_args())
