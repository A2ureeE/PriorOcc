"""Run the same deployment transforms and two independent replicas for M1 and PriorOcc."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import inference as deploy
from tools.eval import bench_v336 as bench

online,packed,valid,base = bench.online,bench.packed,bench.valid,bench.base
require,digest = bench.require,bench.digest
ARMS = tuple(model+'_'+mode for model in ('m1','refit') for mode in ('original','fold','graph'))


class Stream(online.Stream):
    def __init__(self,source,seed=0,graphs=False):
        packed.Stream.__init__(self,source,seed=seed,prepared=False)
        self.merged = deploy.fold(self.model)
        packed.preconvert(self.model)
        self.graphs = deploy.capture(self.model) if graphs else ()


def build(args,arm,seed):
    family,mode = arm.split('_')
    if mode=='original':
        return bench.get(args,family+'_limited',seed)
    if family=='refit':
        runner = Stream(args.source,seed,mode=='graph')
    else:
        model = base.t.cache.ref.Reference(args.source).cuda().eval().requires_grad_(False)
        model.to(memory_format=torch.channels_last)
        merged = deploy.fold(model)
        packed.preconvert(model)
        runner = bench.Matched(model,'clock')
        runner.merged = merged
        runner.graphs = deploy.capture(model) if mode=='graph' else ()
    require(runner.merged==68,'Expected 53 image and 15 spatial normalizations')
    return runner


def prime(runner,frames,seed):
    for frame in frames[:4]:
        runner.step(frame.rgb,online.inputs(frame),seed)
    torch.cuda.synchronize()
    runner.reset()


def memory(args,arm,frames):
    start = bench.release()
    require(start<32.,'Large tensors retained')
    runner = build(args,arm,0)
    prime(runner,frames,0)
    ready = torch.cuda.memory_allocated()/2**20
    torch.cuda.reset_peak_memory_stats()
    for frame in frames:
        label = runner.step(frame.rgb,online.inputs(frame),0)
        require(label.is_cuda and tuple(label.shape)==(5,200,200,16),'Incomplete labels')
        del label
        torch.cuda.synchronize()
    return dict(empty=start,ready=ready,peak=torch.cuda.max_memory_allocated()/2**20,
                reserved=torch.cuda.max_memory_reserved()/2**20,frames=len(frames))


def profile(args,data,frames,seed):
    bench.release()
    runners = {arm:build(args,arm,seed) for arm in ARMS}
    for runner in runners.values():
        prime(runner,frames,seed)
    queues = {key:valid.Delayed(len(frames),data.anchors,data.scenes) for key in ARMS}
    rng = np.random.default_rng(341+seed)
    mismatches = {k:np.zeros(5,dtype='i8') for k in ARMS if k.endswith('graph')}
    timing = []
    for i,frame in enumerate(frames):
        geometry = online.inputs(frame)
        cold = geometry[-1][1]==0.
        out = {}
        for slot,key in enumerate(rng.permutation(ARMS).tolist()):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = bench.perf_counter()
            label = runners[key].step(frame.rgb,geometry,seed)
            torch.cuda.synchronize()
            ms = (bench.perf_counter()-start)*1.e3
            peak = torch.cuda.max_memory_allocated()
            require(label.is_cuda and tuple(label.shape)==(5,200,200,16) and label.dtype==torch.uint8,'Bad output')
            timing.append(dict(name=key,seed=seed,frame=i,slot=slot,scene=data.scenes[i],cold=bool(cold),
                               ms=ms,increment_mib=(peak-before)/2**20))
            out[key] = label.cpu().numpy()
            del label
        for key in mismatches:
            mismatches[key] += (out[key]!=out[key.replace('graph','fold')]).sum((1,2,3))
        y,mask = data.read(i)
        for k,label in out.items():
            queues[k].score(i,label,y,mask)
        if not i%40:
            print(seed,i,flush=True)
    for key,counts in mismatches.items():
        require(all(g.calls==4+len(frames) for g in runners[key].graphs),'Graph did not replay')
        require(max(counts)<.003*len(frames)*640000,'State changed under capture')
    return timing,np.stack([q.finish() for q in queues.values()]),{k:v.tolist() for k,v in mismatches.items()}


def verify(data,cm):
    path = Path('experiment_reports/v336/counts.npz')
    require(digest(path)==json.loads(path.with_name('record.json').read_text())['outputs']['counts.npz'],
            'Changed v33.6 results')
    rates = {}
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['tokens'],data.tokens)
        for key,trial in zip(ARMS,cm):
            before = f['cm'][list(f['arms']).index(key.split('_')[0]+'_limited')]
            np.testing.assert_array_equal(trial.sum(-1),before.sum(-1))
            rate = np.abs(trial.astype('i8')-before).sum((1,2,3,4))*.5/before.sum((1,2,3,4))
            rates[key] = rate.tolist()
            if key.endswith('original'):
                require(max(rate)<.003,'Different starting condition')
    return dict(digest=digest(path),rates=rates)

@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'New measurement directory only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    sources = (__file__,deploy.__file__,bench.__file__,online.__file__,base.__file__,packed.__file__)
    code = bench.driver.sources(sources)
    _,data = bench.sequence.splits(args.root,'v1.0-mini')
    frames = []
    for i in range(len(data.tokens)):
        f = data.current(i)
        frames.append(f._replace(rgb=f.rgb.pin_memory()))
    isolated = {}
    for arm in ARMS:
        isolated[arm] = memory(args,arm,frames)
        print(arm,isolated[arm],flush=True)
    rows,counts,errors = [],[],[]
    for seed in range(2):
        trials,values,mismatch = profile(args,data,frames,seed)
        rows.extend(trials)
        counts.append(values)
        errors.append(mismatch)
    cm = np.stack(counts,axis=1)
    controls = verify(data,cm)
    times = bench.prev.b.statistics(rows)
    scenes = np.array(data.scenes)
    anchor = np.zeros(len(scenes),dtype=bool)
    anchor[list(data.anchors)] = True
    report = dict(code=code,controls=controls,time=times,memory=isolated,differences=errors,
                  source=digest(args.source),weights=digest(packed.ROOT/'record.json'),val=data.identity,
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for item in times:
        require(item['steady']['observations']==316,'Timing population changed')
    require(code==bench.driver.sources(sources),'Model changed')
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'counts.npz',cm=cm,arms=ARMS,scenes=scenes,tokens=data.tokens,anchors=anchor)
    stats,details = [],[]
    for group,mask in [('all',slice(None))]+[(name,scenes==name) for name in np.unique(scenes)]:
        for key,field in zip(ARMS,cm):
            row,classes = valid.audit_v280.collect(key,group,field[:,mask].sum(1,dtype='i8'))
            stats.append(row)
            details.extend(classes)
            if group=='all':
                timing = next(v['steady'] for v in times if v['variant']==key)
                print(key,round(timing['per_second'],2),*[round(row[k],5) for k in ('now','future','vru_future')])
    for name,values in [('timings',rows),('scores',stats),('classes',details)]:
        valid.audit_v280.dev.a.write(args.out/(name+'.csv'),values)
    report['outputs'] = {p.name:digest(p) for p in args.out.iterdir()}
    (args.out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    for name in ('root','source','out'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
