"""Paired online replay of the same two origins with sparse GPU arrivals.

CPU work for region matching, transfer, all learned modules and the current
and four future label volumes are timed together. Images are staged before
the timed boundary. Independent seeds have separate chronological passes.
"""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
from time import perf_counter
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v289 as online, bench_v278 as last, audit_v285 as dev
from tools.eval import stream_v293 as accelerated

t,c,b = last.t,last.c,last.b
require,digest = last.require,last.digest
REGISTRY = ('clock','prior','double','fast')
ROOT = Path('experiment_reports/v293')


def stream(model,arm):
    if arm=='fast':
        return accelerated.Stream(model)
    if arm=='double':
        return online.Stream(model)
    return last.use.Stream(model,arm)


def validate(model,data,images,host,smoke):
    check = accelerated.Stream(model,inspect=True)
    indices = list(range(4 if smoke else 10))
    for j in indices:
        host.copy_(images[j])
        result = check.step(host,last.use.observations(data.geometry,j,'prior'))
        require(result.shape==(5,200,200,16),'Wrong output')
    require(len(check.checks)>0,'Need a three-frame track')
    return np.asarray(check.checks).reshape(-1,2).max(0).tolist()


def measure(model,name,data,images,host):
    gc.collect()
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    obj = stream(model,name)
    for j in range(6):
        host.copy_(images[j])
        inputs = last.use.observations(data.geometry,j,'prior')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        live = obj.step(host,inputs)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del live
    return dict(model_mib=start/2**20,peak_mib=peak/2**20,retained_mib=torch.cuda.memory_allocated()/2**20)


def replay(count,order,arm,previous,report):
    if arm=='clock':
        data,_,_ = dev.dev.a.load(Path('experiment_reports/v277/m1clock'))
        ref = np.stack([data['fitted'+str(s)][order] for s in t.SEEDS])
    else:
        which = {'fast':'mixboth','prior':'still','double':'mixboth'}[arm]
        a = list(previous['arms']).index(which)
        ref = previous['cm'][a][:,order]
    np.testing.assert_array_equal(ref.sum(-1),count.sum(-1))
    diff = np.abs(count-ref.astype(np.int64))
    return dict(min_changed=int(diff.sum()//2),fraction=float(diff.sum()/2/ref.sum()),
                reference=report)


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Empty replay directory required')
    model,_ = c.models(args.source)
    model.to(memory_format=torch.channels_last)
    data,(labels,masks),images = b.split()
    host = torch.empty_like(images[0],pin_memory=True)
    checked = validate(model,data,images,host,args.smoke)
    print('actor extraction verified',max(checked),flush=True)
    order = list(range(6 if args.smoke else len(images)))
    if not args.smoke:
        previous,_,_ = dev.read(args.reference)
        np.testing.assert_array_equal(previous['tokens'],data.geometry['tokens'])
    memory = {a:measure(model,a,data,images,host) for a in REGISTRY}
    models = {a:stream(model,a) for a in REGISTRY}
    counts = {a:np.zeros((2,len(order),5,18,18),'i4') for a in REGISTRY}
    rows,delta = [],[]
    for seed in t.SEEDS:
        for instance in models.values():
            instance.reset()
        rng = np.random.default_rng(293+seed)
        for j in order:
            host.copy_(images[j])
            inputs = last.use.observations(data.geometry,j,'prior')
            cold = j==0 or data.scenes[j]!=data.scenes[j-1]
            out = {}
            for slot,name in enumerate(rng.permutation(list(REGISTRY)).tolist()):
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                live = models[name].step(host,inputs,seed)
                torch.cuda.synchronize()
                ms = (perf_counter()-start)*1.e3
                peak = torch.cuda.max_memory_allocated()
                if seed==0:
                    rows.append(dict(name=name,slot=slot,frame=j,scene=str(data.scenes[j]),cold=cold,ms=ms,
                                     increment_mib=(peak-before)/2**20))
                require(live.shape==(5,200,200,16) and live.dtype==torch.uint8 and live.is_cuda,'Invalid readout')
                out[name] = live.cpu().numpy()
                del live
            disagreement = np.count_nonzero(out['double'][0]!=out['fast'][0])
            # Independent atomic pooling can affect a few labels around ties.
            require(disagreement<640,'Unexpected accelerated current-frame difference')
            forecast = np.count_nonzero(out['double'][1:]!=out['fast'][1:])
            dual = np.count_nonzero(out['prior'][0]!=out['double'][0])
            if min(inputs[3])==0:
                require(dual<640,'Unexpected startup movement')
            delta.append(dict(seed=seed,frame=j,changed=int(disagreement),forecast=int(forecast),dual=int(dual)))
            for k in range(5 if j in data.anchors else 1):
                t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
                i = data.ids[j+k]
                for name,vol in out.items():
                    counts[name][seed,j,k] = t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),vol[k])
            if j%40==0:
                print(seed,j,flush=True)
    summary = b.statistics(rows)
    for timing in summary:
        name = timing['variant']
        out = args.out/name
        out.mkdir(parents=True)
        metrics = c.summarize(out,counts[name],data,order,['fitted0','fitted1'])
        check = None if args.smoke else replay(counts[name],order,name,previous,digest(args.reference/'record.json'))
        record = dict(counts=digest(out/'counts.npz'),metrics=metrics,timing=timing,memory=memory[name],
                      smoke=args.smoke,source=models[name].metadata,replay=check)
        (out/'results.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(name,round(timing['steady']['per_second'],3),*[round(np.mean([m[k] for m in metrics.values()]),5)
                        for k in ('now','future_mean','two_seconds')],round(memory[name]['peak_mib'],2),flush=True)
    last.audit.write(args.out/'timings.csv',rows)
    last.audit.write(args.out/'current.csv',delta)
    files = [Path(m.__file__) for m in (online,online.columns,online.link,online.route,online.exchange,
             online.link.pair,online.tracks,online.mixture,accelerated,accelerated.fast,accelerated.sparse,last,last.use,last.use.fast,last.use.ev,t.kernel,b,dev)]
    files += [Path(__file__),accelerated.fast.SOURCE,args.out/'timings.csv',args.out/'current.csv']
    info = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),smoke=args.smoke,seed=0,
                frames=len(order),timing=summary,packed_check=checked,memory=memory,
                inputs={p.name:digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--reference',type=Path,default=Path('experiment_reports/v285dev'))
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
