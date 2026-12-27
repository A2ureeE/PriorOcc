"""Compare complete forwards, exact downstream gradients and observed replay costs.

No model selection. All programs start from the same origin and consume
the same RGB/label/odometry windows. Timed CUDA updates include assembly,
AdamW and clipping. No checkpoint writes and no validation frames.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import probe_readout_v187 as probe, protocol_v150 as base
from tools.eval import train_causal_camera as run

t = run.train


def signature(pairs):
    state = sha256()
    for name,p in pairs:
        state.update(name.encode())
        if p is not None:
            state.update(memoryview(p.detach().cpu().contiguous().numpy()))
    return state.hexdigest()


def rng(cuda):
    states = [('cpu',torch.get_rng_state())]
    if cuda:
        states.append(('cuda',torch.cuda.get_rng_state()))
    return signature(states)


def check_first(model,batch,seed,cuda):
    observed = []
    encode = model.encoder.encode
    def hook(x,**kwargs):
        observed.append([int(len(x)),torch.is_grad_enabled()])
        return encode(x,**kwargs)
    model.encoder.encode = hook
    initial = signature(model.state_dict().items())
    torch.manual_seed(631+seed)
    out = model.train_step(batch)
    out['loss'].backward()
    norms = t.norms(model)
    post = signature((k,p.grad) for k,p in model.named_parameters() if not k.startswith('encoder.'))
    enc = signature((k,p.grad) for k,p in model.encoder.named_parameters())
    if not (min(norms)>0 and np.isfinite(norms).all() and np.isfinite(float(out['loss'].detach()))):
        raise ValueError('Disconnected or nonfinite trial')
    return dict(loss=out['log_vars']['loss'],rng=rng(cuda),calls=observed,state=initial,
                downstream=post,encoder=enc,norms=norms)


def speed(model,data,seed,n):
    groups = [dict(params=m.parameters(),lr=lr)
              for m,lr in ((model.spatial,1.e-4),(model.head,3.e-3),(model.encoder,1.e-5))]
    opt = torch.optim.AdamW(groups,weight_decay=1.e-4,fused=True)
    params = list(model.parameters())
    batches = t.batches(data.ids,seed,0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6*len(batches))
    torch.manual_seed(631+seed)
    durations,losses,norms = [],[],[]
    for j,ids in enumerate(batches[:n+3]):
        if len(ids)!=4:
            raise ValueError('Expect a complete batch')
        torch.cuda.synchronize()
        if j==3:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        batch = data.batch(ids)
        opt.zero_grad(set_to_none=True)
        out = model.train_step(batch)
        out['loss'].backward()
        norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter()-start)
        losses.append(out['log_vars']['loss'])
        norms.append(float(norm))
        del out,batch,norm
    if not np.isfinite(losses).all():
        raise ValueError('Nonfinite run')
    return dict(timing=durations,losses=losses,norms=norms,warmup=3,
                windows_per_second=4*n/sum(durations[3:]),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main(args):
    if args.cuda!=torch.cuda.is_available() or args.out.exists():
        raise ValueError('Select the device explicitly, and a fresh path')
    if args.cuda and args.batch!=4:
        raise ValueError('Throughput must use B4')
    torch.set_num_threads(2 if args.cuda else 1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    spec,identity = run.identity('v204')
    _,origins,data,_ = run.base.load_data()
    run.check_reference(origins,data)
    arms = ['reflect',*spec.ARMS]
    checks = []
    timings = []
    for seed in (0,1):
        batch = data.batch(t.batches(data.ids,seed,0)[0][:args.batch])
        rows = {}
        for arm in arms:
            core = probe.initialize(base if arm=='reflect' else spec,origins[seed],seed,data,arm,True)
            if args.cuda:
                core.cuda()
            row = check_first(core,batch,seed,args.cuda)
            if arm!='reflect':
                ctrl = rows['reflect']
                if (any(row[k]!=ctrl[k] for k in ('state','rng')) or
                        row['encoder']==ctrl['encoder'] or
                        [c[0] for c in row['calls']]!=[6*args.batch,6*args.batch,3*args.batch]):
                    raise ValueError(f'Incorrect replay {row}')
                if args.cuda:
                    torch.testing.assert_close(torch.tensor([row['loss'],*row['norms'][1:]]),
                                               torch.tensor([ctrl['loss'],*ctrl['norms'][1:]]),rtol=.001,atol=1e-5)
                elif row['downstream']!=ctrl['downstream'] or row['loss']!=ctrl['loss']:
                    raise ValueError('Changed downstream derivatives')
            print(seed,arm,row['calls'],row['loss'],row['norms'][0],flush=True)
            rows[arm] = row
            del core
            gc.collect()
            if args.cuda:
                torch.cuda.empty_cache()
        checks.append(rows)
        del batch
    if args.cuda:
        timing_order = ('reflect','sample_uniform','sample_paired')
        for seed in (0,1):
            for arm in timing_order[::1 if not seed else -1]:
                spec0 = base if arm=='reflect' else spec
                core = run.base.student(spec0,arm,seed,origins[seed],data)
                row = speed(core,data,seed,args.steps)
                print(seed,arm,row['windows_per_second'],row['peak_mib'],flush=True)
                timings.append(dict(arm=arm,seed=seed,**row))
                del core
                gc.collect()
                torch.cuda.empty_cache()
    report = dict(identity=identity,script=run.digest(Path(__file__)),torch=torch.__version__,
                  device=torch.cuda.get_device_name() if args.cuda else 'cpu',
                  batch=args.batch,checks=checks,timings=timings)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--batch',type=int,choices=(1,4),default=1)
    p.add_argument('--steps',type=int,default=12,choices=range(4,48))
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
