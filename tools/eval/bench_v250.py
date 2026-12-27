"""Check projection, then interleave complete CPU-RGB to GPU-label replays.

The semantic correction is seed specific. Each seed gets a separate full
chronological pass including a reset and the correct previous posterior.
Timing covers only seed zero, with the same boundaries as v23.0 and v23.8.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v250 as use, bench_stream_v230 as b, audit_v211 as audit

require,digest,c,t = use.require,use.digest,use.c,use.t
DEFAULT = ('native.fast','all_restore.fast','inverse8.fast','pixel.fast',
           'semantic.torch','semantic.fast','surface.fast','independent.fast')


@torch.inference_mode()
def check(model,methods,smoke):
    train,_ = use.f.labels.open_train()
    rows = []
    for arm in sorted(set(k.split('.')[0] for k in methods)&set(use.POSITION)):
        ref = use.Stream(model,arm,'torch')
        fast = use.Stream(model,arm,'fast')
        for j in ([2] if smoke else sorted(train.anchors)[::11]):
            x,k,e = c.frame(train,j)
            seed = int(j%2)
            grid,trace,weight = ref.lift(x,k,e,seed,True)
            aligned,cue,profile = fast.lift(x,k,e,seed,True)
            rel = float((grid-aligned).norm()/grid.norm().clamp_min(1.e-30))
            err = (use.q.rule.moments(weight)-use.q.rule.moments(profile)).abs().amax(0)
            raw = model.spatial(grid)[0]
            oracle = ref.adjust(raw,trace,seed)
            same = fast.adjust(raw,cue,seed)
            test = fast.adjust(model.spatial(aligned)[0],cue,seed)
            drift = float((same.float()-oracle.float()).abs().max())
            drift_end = float((test.float()-oracle.float()).abs().mean())
            change = int((test.argmax(3)!=oracle.argmax(3)).sum())
            require(torch.isfinite(test).all() and float(profile.min())>=0. and err[0]<3.e-6 and err[1]<2.e-4
                    and rel<5.e-5 and drift<.002 and drift_end<2.e-6 and change<65,
                    f'Unmatched {arm} at {j}: {rel}, {err}, {drift}, {drift_end}, {change}')
            rows.append(dict(arm=arm,j=int(j),seed=seed,relative=rel,total=float(err[0]),moment=float(err[1]),
                             field_max=drift,posterior_mean=drift_end,flips=change))
        print('checked',arm,len(rows),flush=True)
    return rows


def compare(out,arm,order):
    folder,_ = use.report(arm)
    with np.load(folder/'counts.npz',allow_pickle=False) as ref,np.load(out/'counts.npz',allow_pickle=False) as new:
        for key in ('tokens','indices','anchor','scenes'):
            np.testing.assert_array_equal(ref[key][order],new[key])
        values = {}
        for j,mode in enumerate(new['modes']):
            a = ref['cm'][list(ref['modes']).index(mode),order].astype(np.int64)
            y = new['cm'][j]
            np.testing.assert_array_equal(a.sum(-1),y.sum(-1))
            values[str(mode)] = float(np.abs(a-y).sum()/2/y.sum())
    return values


@torch.inference_mode()
def assess(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Need a fresh benchmark')
    model,_ = c.models(args.source)
    checked = check(model,args.modes,args.smoke)
    require(len(checked)>0,'Include an updated projection')
    model.to(memory_format=torch.channels_last)
    data,(labels,masks),images = b.split()
    streams = {name:use.Stream(model,*name.split('.')) for name in args.modes}
    order = list(range(3 if args.smoke else len(data.ids)))
    counts = {name:np.zeros((2,len(order),5,18,18),np.int32) for name in args.modes}
    host = torch.empty_like(images[0],pin_memory=True)
    def frame(j):
        host.copy_(images[j])
        return use.st.observations(data.geometry,j)
    for _ in range(2):
        for j in range(3):
            calib = frame(j)
            for stream in streams.values():
                stream.step(host,calib)
            torch.cuda.synchronize()
    rows = []
    for seed in t.SEEDS:
        rng = np.random.default_rng(230+seed)
        for stream in streams.values():
            stream.reset()
        for j in order:
            calib = frame(j)
            cold = j==0 or data.scenes[j]!=data.scenes[j-1]
            for slot,name in enumerate(rng.permutation(list(streams)).tolist()):
                stream = streams[name]
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                labels_gpu,pair,pose,reset = stream.step(host,calib,seed)
                torch.cuda.synchronize()
                elapsed = 1.e3*(perf_counter()-start)
                peak = torch.cuda.max_memory_allocated()
                require(reset==cold and labels_gpu.shape==(5,200,200,16) and
                        torch.isfinite(pair[1]).all() and (pair[1].float().sum(-1)-1.).abs().max()<.001,
                        'Invalid output or history reset')
                if seed==0:
                    rows.append(dict(name=name,slot=slot,frame=j,scene=str(data.scenes[j]),cold=cold,ms=elapsed,
                                     increment_mib=(peak-before)/2**20,all_streams_mib=peak/2**20))
                pred = labels_gpu.cpu().numpy()
                for k in range(5 if j in data.anchors else 1):
                    t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
                    i = data.ids[j+k]
                    counts[name][seed,j,k] = t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),pred[k])
                del labels_gpu,pair,pred
            if j%40==0:
                print('frame',seed,j,flush=True)
    summary = b.statistics(rows)
    for record in summary:
        name = record['variant']
        out = args.out/name
        out.mkdir(parents=True)
        values = c.summarize(out,counts[name],data,order,['fitted0','fitted1'])
        errors = compare(out,name.split('.')[0],order)
        report = dict(metrics=values,smoke=args.smoke,counts=digest(out/'counts.npz'),reference=streams[name].metadata,
                      timings=record,minimum_histogram_difference=errors)
        (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(name,round(record['steady']['per_second'],2),*[round(np.mean([m[k] for m in values.values()]),4)
                  for k in ('now','future_mean','two_seconds')],flush=True)
    audit.write(args.out/'verified.csv',checked)
    audit.write(args.out/'timings.csv',rows)
    files = [Path(k.__file__) for k in (b,use,use.st,use.fast,use.fast.old,use.fast.tr,t.kernel)]+[
        use.SCHEDULE,Path(__file__),args.out/'timings.csv',args.out/'verified.csv']
    manifest = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),smoke=args.smoke,
                    frames=len(order),timed_seed=0,separate_replays=True,precision='fp16_fp32',timing=summary,
                    inputs={p.name:digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',default=DEFAULT)
    p.add_argument('--smoke',action='store_true')
    assess(p.parse_args())
