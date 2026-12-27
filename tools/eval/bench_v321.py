"""Replay the packaged learned model and check the two fused GPU operators.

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
from tools.eval import stream_v293 as accelerated, stream_v308 as candidate, stream_v309 as recurrent

from tools.eval import stream_v321 as packed
from projects.priorocc31 import projection

t,c,b = last.t,last.c,last.b
require,digest = last.require,last.digest
COMPACT = ('refit','fused','prepared')
REGISTRY = ('clock','preclock','recur',*COMPACT)
ROOT = Path('experiment_reports/v321')


def stream(model,arm):
    if arm in COMPACT:
        return packed.Stream(model,fused=arm!='refit',prepared=arm=='prepared')
    if arm=='preclock':
        return last.use.Stream(model,'clock')
    if arm=='recur':
        return recurrent.Stream(model)
    return last.use.Stream(model,arm)


def validate(model,data,images,host,smoke):
    check = packed.Stream(model,inspect=True)
    ids = list(range(4 if smoke else 10))
    require(len(ids)>2,'Need motion')
    for j in ids:
        host.copy_(images[j])
        result = check.step(host,last.use.observations(data.geometry,j,'prior'))
        require(result.shape==(5,200,200,16),'Wrong output')
    require(len(check.checks)>0,'No trajectory verified')
    return dict(transport=np.asarray(check.checks).reshape(-1,2).max(0).tolist(),
                operators=check.verification)


def measure(model,name,data,images,host):
    gc.collect()
    torch.cuda.synchronize()
    obj = stream(model,name)
    start = torch.cuda.memory_allocated()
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


def paired(count,order,name,root):
    if name not in ('clock','preclock'):
        archive = Path('experiment_reports/v307/test' if name=='recur' else 'experiment_reports/v312/test')
        target = 'recur' if name=='recur' else 'refit'
        rec = archive/'record.json'
        require(digest(archive/'counts.npz')==json.loads(rec.read_text())['outputs']['counts'],
                'Changed combined reference')
        with np.load(archive/'counts.npz',allow_pickle=False) as f:
            expected = f['cm'][list(f['arms']).index(target)][:,order]
    else:
        data,_,_ = dev.dev.a.load(Path('experiment_reports/v277/m1clock'))
        expected = np.stack([data['fitted'+str(s)][order] for s in t.SEEDS])
        rec = Path('experiment_reports/v277/m1clock/results.json')
    np.testing.assert_array_equal(expected.sum(-1),count.sum(-1))
    change = int(np.abs(count-expected.astype('i8')).sum()//2)
    require(change/expected.sum()<.003,'Timing reference not reproduced')
    return dict(min_changed=change,fraction=float(change/expected.sum()),reference=digest(rec))


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Empty replay directory required')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    data,(labels,masks),images = b.split()
    host = torch.empty_like(images[0],pin_memory=True)
    checked = validate(args.source,data,images,host,args.smoke)
    print('actor extraction verified',max(checked['transport']),flush=True)
    order = list(range(6 if args.smoke else len(images)))
    if not args.smoke:
        previous,_,_ = dev.read(args.reference)
        np.testing.assert_array_equal(previous['tokens'],data.geometry['tokens'])
    memory = {a:measure(args.source,a,data,images,host) for a in COMPACT}
    model,_ = c.models(args.source)
    model.to(memory_format=torch.channels_last)
    del _
    memory.update({a:measure(model,a,data,images,host) for a in ('clock','recur')})
    packed.preconvert(model)
    memory['preclock'] = measure(model,'preclock',data,images,host)
    models = {'preclock':stream(model,'preclock')}
    full,_ = c.models(args.source)
    full.to(memory_format=torch.channels_last)
    del _
    models.update({a:stream(full,a) for a in ('clock','recur')})
    models.update({a:stream(args.source,a) for a in COMPACT})
    counts = {a:np.zeros((2,len(order),5,18,18),'i4') for a in REGISTRY}
    rows = []
    for seed in t.SEEDS:
        for name in ('recur',*COMPACT):
            models[name].configure(seed)
        for instance in models.values():
            instance.reset()
        rng = np.random.default_rng(309+seed)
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
        check = None if args.smoke else paired(counts[name],order,name,args.reference)
        record = dict(counts=digest(out/'counts.npz'),metrics=metrics,timing=timing,memory=memory[name],
                      smoke=args.smoke,source=(digest(packed.ROOT/'record.json') if name in COMPACT
                                             else models[name].metadata),replay=check)
        (out/'results.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(name,round(timing['steady']['per_second'],3),*[round(np.mean([m[k] for m in metrics.values()]),5)
                        for k in ('now','future_mean','two_seconds')],round(memory[name]['peak_mib'],2),flush=True)
    last.audit.write(args.out/'timings.csv',rows)
    files = [Path(m.__file__) for m in (online,online.columns,online.link,online.route,online.link.pair,
             accelerated,accelerated.fast,accelerated.sparse,last,last.use,last.use.fast,last.use.ev,
             t.kernel,b,dev,candidate,candidate.fast,candidate.weights,candidate.halo,candidate.weights.prior,recurrent,recurrent.state,
             packed,packed.fast)]
    files += [Path(__file__),accelerated.fast.SOURCE,candidate.halo.SOURCE,args.out/'timings.csv',
              candidate.weights.ROOT/'record.json',packed.ROOT/'record.json',
              *(Path(m.__file__).resolve().relative_to(Path.cwd()) for m in (packed.learned,packed.camera,projection))]
    info = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),smoke=args.smoke,seed=0,
                frames=len(order),timing=summary,packed_check=checked,memory=memory,
                inputs={str(p):digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--reference',type=Path,default=Path('experiment_reports/v285dev'))
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
