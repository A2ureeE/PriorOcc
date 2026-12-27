"""Paired timing of specialized projections with matched input, calibration and logits."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json
import platform
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_v217 as bench, quick_v217 as quick, factor_v217 as factor

run,require = bench.run,bench.run.require
MODES = (*quick.MODES,'generic')


def summarize(records):
    phases = sorted({r['phase'] for r in records})
    modes = sorted({r['mode'] for r in records})
    summary = []
    for phase in phases:
        def paired(mode):
            sub = [r for r in records if (r['phase'],r['mode'])==(phase,mode)]
            keys = [(r['scene'],r['frame'],r['trial']) for r in sub]
            require(len(keys)==len(set(keys)),'Duplicated trial')
            return keys,np.array([r['ms'] for r in sub]),[r['extra_peak_mib'] for r in sub]
        start,base,_ = paired('native')
        for mode in modes:
            keys,durations,peaks = paired(mode)
            require(keys==start and (durations>0.).all(),'Unmatched times')
            summary.append(dict(phase=phase,mode=mode,n=len(keys),median_ms=np.median(durations),
                                p90_ms=np.percentile(durations,90),delta_ms=np.median(durations-base),
                                median_speed_ratio=np.median(base/durations),
                                faster=int((durations<base).sum()),max_extra_mib=max(peaks) if peaks[0] is not None else None))
    return summary


def verify(folder):
    """Reconstruct the v217 generic or quick timing table and verify all trial pairings."""
    meta = json.loads((folder/'summary.json').read_text())
    for name,expected in meta['sha256'].items():
        source = folder/name if name.endswith('.csv') else Path(__file__).parent/name
        require(run.reg.digest(source)==expected,'Timing source changed')
    n = len(meta['sampled'])*meta['repeat']
    with (folder/'trials.csv').open() as f:
        rows = list(csv.DictReader(f))
    ranks = defaultdict(list)
    for row in rows:
        require(row['mode'] in meta['modes'] and row['phase'] in meta['phases'] and
                0<=int(row['trial'])<meta['repeat'],'Unknown trial')
        row['ms'] = float(row['ms'])
        row['extra_peak_mib'] = float(row['extra_peak_mib']) if row['extra_peak_mib'] else None
        ranks[row['phase'],row['frame'],row['trial']].append(int(row['rank']))
    require(len(ranks)==n*len(meta['phases']) and
            all(sorted(v)==list(range(len(meta['modes']))) for v in ranks.values()),'Missing timings')
    measures = {(r['phase'],r['mode']):r for r in summarize(rows)}
    with (folder/'timing.csv').open() as f:
        for row in csv.DictReader(f):
            predicted = measures.pop((row['phase'],row['mode']))
            require(predicted['n']==n,'Wrong sample count')
            for key in ('n','median_ms','p90_ms','delta_ms','median_speed_ratio','faster','max_extra_mib'):
                if predicted[key] is not None:
                    require(abs(float(row[key])-predicted[key])<1.e-8,'Timing summary mismatch')
    require(not measures,'Missing summary')
    return len(rows)


def batch_indices(ds,j,n):
    keep = [i for i,s in enumerate(ds.scenes) if s==ds.scenes[j]]
    require(1<=n<=len(keep),'Insufficient same-scene windows')
    start = min(keep.index(j),len(keep)-n)
    return [ds.indices[k] for k in keep[start:start+n]]


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and args.warmup>0 and args.repeat>0 and args.modes[0]=='native'
            and len(set(args.modes))==len(args.modes),'Need fresh directory and matched comparisons')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ds,table,fpn,info,model,weights,rows = run.inputs(args)
    chosen = run.samples(ds,args.per_scene)
    phases = ['lift']+(['lift_and_spatial'] if args.spatial else [])
    rng = np.random.default_rng(217)
    records,errors = [],defaultdict(float)
    for j in chosen:
        scene = ds.scenes[j]
        index = batch_indices(ds,j,args.batch)
        x = torch.cat([fpn[t] for t in index],0).to(args.device)
        k,pose = [torch.from_numpy(table[key][index]).to(args.device) for key in ('K',args.clock)]
        fold = info['fold'][scene]
        weight,row = weights[fold],rows[fold]

        def project(mode):
            if mode=='generic':
                return bench.project(model,x,k,pose,weight,row,'top2')
            return quick.lift(model,x,k,pose,mode,weight)

        # Check the measured single-pass lift for every warmup sample before retaining a trial.
        for start,t in enumerate(index):
            case = factor.Case(*run.observation(table,fpn,info,model,weights,rows,ds,t,args.clock))
            for mode in args.modes:
                name = mode if mode!='generic' else 'top2'
                actual = project(mode)[start:start+1]
                ref = case.a.base if name=='drop' else case.bev(name,case.policy(name))
                diff = float((actual-ref).abs().max()/ref.abs().max().clamp_min(1.))
                require(diff<.001,'The fast path changed the frozen reference')
                errors[mode] = max(errors[mode],diff)
                del actual,ref
            del case
        for phase in phases:
            for step in range(-args.warmup,args.repeat):
                for rank,mode in enumerate(rng.permutation(args.modes)):
                    def call():
                        bev = project(mode)
                        return model.spatial(bev) if phase=='lift_and_spatial' else bev
                    duration,peak,output = bench.one(args.device,call)
                    del output
                    if step >= 0:
                        records.append(dict(phase=phase,scene=scene,frame=index[0],trial=step,rank=rank,
                                            mode=str(mode),ms=duration,extra_peak_mib=peak))
        print(scene,index,len(records),flush=True)
    summary = summarize(records)
    args.out.mkdir(parents=True)
    run.save(args.out/'trials.csv',records)
    run.save(args.out/'timing.csv',summary)
    files = [Path(m.__file__) for m in (bench,run,run.low,run.prior,run.space,quick,factor)]
    files.extend([Path(__file__),args.out/'trials.csv',args.out/'timing.csv'])
    meta = dict(identity=info,batch=args.batch,clock=args.clock,torch=str(torch.__version__),
                device=args.device,hardware=torch.cuda.get_device_name() if args.device=='cuda' else platform.processor(),
                warmup=args.warmup,repeat=args.repeat,modes=args.modes,phases=phases,
                sampled=chosen,max_relative_difference=errors,seed=217,
                sha256={p.name:run.reg.digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    verify(args.out)
    print([(s['phase'],s['mode'],round(s['median_ms'],3),round(s['delta_ms'],3)) for s in summary])


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prior',type=Path,default=run.prior.OUTPUT)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--clock',choices=('lidar','public'),default='lidar')
    p.add_argument('--modes',nargs='+',choices=MODES,default=['native','drop','top2','other','generic'])
    p.add_argument('--spatial',action='store_true')
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--per-scene',type=int,default=1)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeat',type=int,default=8)
    main(p.parse_args())
