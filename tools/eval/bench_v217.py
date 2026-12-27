"""B1 single-pass timings on matched archive frames. Excludes RGB and the image encoder."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v217 as run

low, prior, space = run.low, run.prior, run.space
ALLOWED = ('native','drop',*low.SPARSE)


def project(model,x,k,pose,weight,row,mode):
    """Replay the production path, including the actual 2D predictor only when required."""
    xyz = space.frustum(k,pose)
    p,v = space.distributions(model,x)
    ground = prior.predict(x,weight) if mode in ('semantic','anti','shift') else None
    return low.one_pass(xyz,p,v,mode,ground,row)


def check(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def one(device,action):
    check(device)
    if device=='cuda':
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter_ns()
    result = action()
    check(device)
    ms = (time.perf_counter_ns()-started)/1.e6
    peak = (torch.cuda.max_memory_allocated()-resident)/2**20 if device=='cuda' else None
    return ms,peak,result


@torch.inference_mode()
def main(args):
    if (args.out.exists() or args.warmup < 1 or args.repeat < 1 or args.modes[0] != 'native'
            or len(set(args.modes)) != len(args.modes)):
        raise ValueError('Need native first, distinct alternatives, repeated trials and a fresh output')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ds,table,fpn,identity,model,weights,rows = run.inputs(args)
    device = args.device
    rng = np.random.default_rng(217)
    samples = run.samples(ds,args.per_scene)
    phases = ['lift']+(['lift_and_spatial'] if args.spatial else [])
    times = []
    maxdiff = defaultdict(float)
    for i in samples:
        t,scene = ds.indices[i],ds.scenes[i]
        k = torch.from_numpy(table['K'][t:t+1]).to(device)
        pose = torch.from_numpy(table[args.clock][t:t+1]).to(device)
        x = fpn[t].to(device)
        fold = identity['fold'][scene]
        w,r = weights[fold],rows[fold]
        original = low.Audit(*run.observation(table,fpn,identity,model,weights,rows,ds,t,args.clock))
        for mode in args.modes:
            pred = project(model,x,k,pose,w,r,mode)
            ref = original.apply(mode).bev
            diff = float((pred-ref).abs().max())
            if diff > 1.e-3*max(1.,float(ref.abs().max())):
                raise ValueError('Timing path differs from the tested projection')
            maxdiff[mode] = max(maxdiff[mode],diff)
            del pred,ref
        del original
        for phase in phases:
            for trial in range(-args.warmup,args.repeat):
                for rank,mode in enumerate(rng.permutation(args.modes)):
                    def apply():
                        bev = project(model,x,k,pose,w,r,mode)
                        return model.spatial(bev) if phase == 'lift_and_spatial' else bev
                    duration,peak,value = one(device,apply)
                    del value
                    if trial >= 0:
                        times.append(dict(phase=phase,scene=scene,frame=t,trial=trial,rank=rank,
                                          mode=str(mode),ms=duration,extra_peak_mib=peak))
        print(scene,t,len(times),flush=True)
    results = []
    for phase in phases:
        native = {(r['frame'],r['trial']):r['ms'] for r in times
                  if r['mode']=='native' and r['phase']==phase}
        for mode in args.modes:
            sub = [r for r in times if r['mode']==mode and r['phase']==phase]
            x = np.array([r['ms'] for r in sub])
            y = np.array([native[r['frame'],r['trial']] for r in sub])
            results.append(dict(phase=phase,mode=mode,n=len(x),median_ms=float(np.median(x)),
                                p90_ms=float(np.percentile(x,90)),delta_ms=float(np.median(x-y)),
                                median_speed_ratio=float(np.median(y/x)),faster=int((x<y).sum()),
                                max_extra_mib=max(r['extra_peak_mib'] for r in sub) if device=='cuda' else None))
    args.out.mkdir(parents=True)
    run.save(args.out/'trials.csv',times)
    run.save(args.out/'timing.csv',results)
    sources = [Path(m.__file__) for m in (low,prior,space,run)]+[Path(__file__)]
    summary = dict(identity=identity,batch=1,clock=args.clock,torch=str(torch.__version__),
                   device=device,hardware=torch.cuda.get_device_name() if device=='cuda' else platform.processor(),
                   warmup=args.warmup,repeat=args.repeat,modes=args.modes,phases=phases,
                   sampled=samples,max_difference=maxdiff,seed=217,
                   sha256={p.name:run.reg.digest(p) for p in sources})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(results)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prior',type=Path,default=prior.OUTPUT)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--clock',choices=('lidar','public'),default='lidar')
    p.add_argument('--modes',nargs='+',choices=ALLOWED,default=['native','drop','top2','two','energy','semantic'])
    p.add_argument('--spatial',action='store_true')
    p.add_argument('--per-scene',type=int,default=1)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeat',type=int,default=8)
    main(p.parse_args())
