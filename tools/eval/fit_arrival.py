"""Paired v8.9 pillar readouts with the frozen v8.6 spatial model and dual prior."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import arrival_head as ah
from tools.eval import forecast_paths as fp

bench = fp.tr.bench


@torch.no_grad()
def extract(model, base, pack, ids, anchors, labels, masks, n, seed):
    """Same draws as forecast_paths.training_samples, only after image inference."""
    rng = np.random.default_rng(seed)
    a = len(anchors)
    x = torch.empty((a,200,200,2*ah.CHANNELS),device='cuda',dtype=torch.float16)
    prior = torch.empty((a,5,n,18),device='cuda',dtype=torch.float16)
    source = torch.empty((a,5,n),device='cuda',dtype=torch.int32)
    height = torch.empty_like(source)
    target = torch.empty_like(source,dtype=torch.long)
    slot = {j:r for r,j in enumerate(anchors)}
    for j,obs,delta in fp.observations(model,pack,ids,'acceleration'):
        if j not in slot:
            continue
        r = slot[j]
        for k in range(5):
            i = ids[j+k]
            valid = (masks[i] & (labels[i]<18)).numpy().ravel()
            sel = rng.choice(np.flatnonzero(valid),n,replace=False)
            ix = torch.as_tensor(sel,device='cuda')
            table = fp.indices(delta,k,200,200,'cuda')
            if k==0:
                x[r].copy_(ah.features(obs,table[:,1]))
            scores = base(fp.query(obs,table,ix),k)
            if not scores.isfinite().all():
                raise ValueError('Nonfinite path prior')
            prior[r,k].copy_(scores.clamp_min(1e-12).log())
            source[r,k].copy_(table[ix//16,0])
            height[r,k].copy_(ix%16)
            target[r,k].copy_(torch.as_tensor(labels[i].numpy().ravel()[sel],device='cuda'))
    return x,prior,source,height,target


def training_distribution(logits,mode):
    """Smooth the two actual label decisions: argmax over classes, then winner vs free.

    This is a training surrogate only. The kernel still compares raw scores.
    In the detached control only the free-height update can change the margin
    through its direct gradient. All variants share the same class competition.
    """
    if mode in ah.MODES:
        return logits.softmax(-1)
    if mode not in ah.MARGIN_MODES:
        raise ValueError(mode)
    classes = logits[...,:17]
    winner = classes.amax(-1,keepdim=True)
    if mode=='pillar_detached':
        winner = winner.detach()
    margin = winner-logits[...,17:]
    return torch.cat((classes.softmax(-1)*margin.sigmoid(),(-margin).sigmoid()),-1)


def objective(logits,target,mode='pillar_time'):
    """Macro overlap per horizon, same definition as the existing readout."""
    p = training_distribution(logits,mode)
    return torch.stack([fp.tr.objective(p[:,k].reshape(-1,18),target[:,k].reshape(-1))
                        for k in range(5)]).mean()


def fit(data,mode,seed,args):
    torch.manual_seed(seed)
    x,prior,source,height,target = data
    model = ah.Update('pillar_time' if mode in ah.MARGIN_MODES else mode).cuda().train()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,fused=True)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    history = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    for epoch in range(args.epochs):
        losses = []
        for ix in torch.randperm(len(x),generator=gen,device='cuda').split(args.batch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                update = model(x.index_select(0,ix))
            values = ah.select(update,source[ix],height[ix])
            loss = objective(prior[ix].float()+values,target[ix],mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(loss.detach())
        avg = torch.stack(losses).mean().item()
        if not np.isfinite(avg):
            raise ValueError('Nonfinite update')
        history.append(avg)
    model.eval()
    torch.cuda.synchronize()
    duration = time.perf_counter()-tick
    stats = dict(parameters=sum(p.numel() for p in model.parameters()),seconds=duration,
                 cached_samples_s=len(x)*args.epochs/duration,
                 allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,loss=history)
    print(mode,seed,stats,flush=True)
    return model.record(),stats


def intervene(args):
    """Disable only the change input or freeze the binary occupancy decisions."""
    args.out.mkdir(exist_ok=False,parents=True)
    for path in args.checkpoints:
        src = args.paths/(path.stem+'.json')
        meta = json.loads(src.read_text())
        time_head = meta['routes']['pillar_time']
        bias = meta['routes']['pillar_bias']
        if (time_head['base']!=bias['base'] or meta['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
                or meta['model']!=path.stem.rsplit('_',1)[0] or meta['seed']!=int(path.stem.rsplit('_',1)[1])):
            raise ValueError('Expected same prior and frozen checkpoint')
        meta['routes'] = {m:dict(time_head) for m in ah.INTERVENTIONS}
        meta['routes']['pillar_bias_mask']['mask_shift'] = bias['update']['shift']
        meta['intervention_from'] = hashlib.sha256(src.read_bytes()).hexdigest()
        with (args.out/src.name).open('x') as f:
            json.dump(meta,f,separators=(',',':'),allow_nan=False)
            f.write('\n')


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,train,val,labels,masks = bench.load_mini(args.cache,5)
    training,ta = fp.tr.fc.chronology(pack,train)
    scenes,va = fp.tr.fc.chronology(pack,val)
    if (set(training)&set(scenes) or (len(ta),len(va))!=(206,138) or 'segs' in pack or
            len(set(args.methods))!=len(args.methods)):
        raise ValueError('Expected RGB-only fold 5 with unique methods')
    if args.intervene:
        intervene(args)
    if args.evaluate_only or args.intervene:
        return fp.evaluate(args,pack,val,scenes,va,labels,masks)
    args.out.mkdir(exist_ok=False,parents=True)
    for path in args.checkpoints:
        name,seed = path.stem.rsplit('_',1)
        seed = int(seed)
        meta = json.loads((args.paths/(path.stem+'.json')).read_text())
        bench.verify_fold(path,5)
        fp.check_inputs(meta,pack)
        if (name not in bench.SURFACE_STUDENTS or meta['model']!=name or meta['fold']!=5 or
                meta['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest() or meta['seed']!=seed or
                meta['ego']!='acceleration' or meta['train_scenes']!=sorted(set(training)) or
                meta['train_anchors']!=len(ta) or meta['samples']!=2048):
            raise ValueError('Need corresponding two-frame dual prior')
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval().cuda()
        base = fp.PathHead.restore('dual',meta['routes']['dual']).eval().cuda()
        start = time.perf_counter()
        data = extract(model,base,pack,train,ta,labels,masks,meta['samples'],seed)
        torch.cuda.synchronize()
        setup = time.perf_counter()-start
        storage = sum(t.numel()*t.element_size() for t in data)/2**20
        print('Extracted',path.name,setup,storage,flush=True)
        updates,rows = {},{}
        for mode in args.methods:
            params,rows[mode] = fit(data,mode,seed,args)
            updates[mode] = dict(base=meta['routes']['dual'],update=params)
        meta.update(routes=updates,readout=dict(epochs=args.epochs,batch=args.batch,device=torch.cuda.get_device_name(),
                    prior=str(args.paths),feature_mib=storage,feature_seconds=setup,stats=rows))
        with (args.out/(path.stem+'.json')).open('x') as f:
            json.dump(meta,f,separators=(',',':'),allow_nan=False)
            f.write('\n')
        del data,model,base
        torch.cuda.empty_cache()
    if not args.fit_only:
        fp.evaluate(args,pack,val,scenes,va,labels,masks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path,nargs='+')
    p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--methods',choices=ah.MODES+ah.MARGIN_MODES,nargs='+',default=ah.MODES)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--epochs',type=int,default=8)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument('--fit-only',action='store_true')
    stage.add_argument('--evaluate-only',action='store_true')
    stage.add_argument('--intervene',action='store_true')
    run(p.parse_args())
