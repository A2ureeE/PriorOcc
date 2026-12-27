"""Compare independently exported post-adaptation models on the same causal inputs."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import native, deploy, sequence
from tools import export_priorocc34 as package
from tools.eval import bench_v341 as ref

bench,valid,online,packed = ref.bench,ref.valid,ref.online,ref.packed
require,digest = package.require,package.digest
ROOT = Path('experiment_reports')
REPORTS = dict(prior=('v343','v343b'),m1=('v344_m1','v344b'),native=('v350','v350b'))


def prepare(args,seed):
    results = {}
    for family in args.families:
        tag = REPORTS[family][seed]
        base = REPORTS['m1'][seed] if family=='native' else tag
        weight = args.weights/base/'-1'/'blind.pt'
        path = args.store/f'{family}_{seed}.pt'
        parent = ROOT/base/'-1' if family=='native' else None
        net,source = package.fitted(family,weight,ROOT/tag/'-1',parent)
        require(source['replica']==seed,'Wrong replicate')
        if path.exists():
            sha = digest(path)
            check,fam,src = deploy.read(path,sha)
            require(fam==family and src==source and all(torch.equal(p,check.state_dict()[k])
                    for k,p in net.state_dict().items()),'Unrelated export')
            info = json.loads(path.with_suffix('.json').read_text())
            require(sha==info['sha256'] and info['family']==fam and info['source']==src,'Wrong digest')
        else:
            info = package.save(path,net,family,source)
        results[family] = info
    return results


def load(args,key,seed,report):
    name,mode = key.split('_')
    item = report[seed][name]
    return deploy.load(args.store/f'{name}_{seed}.pt',item['sha256'],mode)


def prime(net,frames):
    for frame in frames[:4]:
        net.predict(frame)
    torch.cuda.synchronize()
    net.reset()


def memory(args,key,frames,report):
    empty = bench.release()
    require(empty<32.,'Other active tensors')
    runner = load(args,key,0,report)
    prime(runner,frames)
    ready = torch.cuda.memory_allocated()/2**20
    torch.cuda.reset_peak_memory_stats()
    for f in frames:
        labels = runner.predict(f)
        require(labels.is_cuda and tuple(labels.shape)==(5,200,200,16),'Incomplete output')
        del labels
        torch.cuda.synchronize()
    return dict(empty=empty,ready=ready,peak=torch.cuda.max_memory_allocated()/2**20,
                reserved=torch.cuda.max_memory_reserved()/2**20,frames=len(frames))


def profile(args,keys,data,frames,seed,report):
    bench.release()
    readers = {key:load(args,key,seed,report) for key in keys}
    for reader in readers.values():
        prime(reader,frames)
    rng = np.random.default_rng(349+seed)
    rows = []
    queues = {key:valid.Delayed(len(frames),data.anchors,data.scenes) for key in keys}
    diff = {name:np.zeros(5,dtype='i8') for name in args.families}
    for i,frame in enumerate(frames):
        out = {}
        for slot,key in enumerate(rng.permutation(keys).tolist()):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = perf_counter()
            label = readers[key].predict(frame)
            torch.cuda.synchronize()
            ms = (perf_counter()-start)*1.e3
            peak = torch.cuda.max_memory_allocated()
            require(label.is_cuda and tuple(label.shape)==(5,200,200,16) and label.dtype==torch.uint8,
                    'Incorrect inference API')
            rows.append(dict(name=key,seed=seed,frame=i,slot=slot,scene=data.scenes[i],
                             cold=bool(frame.gaps[-1]==0.),ms=ms,increment_mib=(peak-before)/2**20))
            out[key] = label.cpu().numpy()
            del label
        gt,mask = data.read(i)
        for name in args.families:
            diff[name] += (out[name+'_base']!=out[name+'_graph']).sum((1,2,3))
        for key in keys:
            queues[key].score(i,out[key],gt,mask)
        if not i%40:
            print('step',seed,i,flush=True)
    for name in args.families:
        graphs = readers[name+'_graph'].graphs
        require(len(graphs)==2 and all(g.calls==4+len(frames) for g in graphs),'Missing graph replays')
    return rows,np.stack([q.finish() for q in queues.values()]),{k:v.tolist() for k,v in diff.items()}


def verify(data,keys,cm,report):
    result = {}
    for key,trial in zip(keys,cm):
        family = key.split('_')[0]
        rates = []
        for s,actual in enumerate(trial):
            path = ROOT/REPORTS[family][s]/'test'/'counts.npz'
            info = json.loads(path.with_name('record.json').read_text())
            require(info['parts']['-1']==report[s][family]['source']['record'] and
                    info['outputs']['counts.npz']==digest(path),'Wrong raw reference')
            with np.load(path,allow_pickle=False) as f:
                np.testing.assert_array_equal(f['tokens'],data.tokens)
                other = f['cm'][list(f['arms']).index(report[s][family]['source']['time'])]
            np.testing.assert_array_equal(actual.sum(-1),other.sum(-1))
            rates.append(float(np.abs(actual.astype('i8')-other).sum()*.5/other.sum()))
        print('replay',key,rates,flush=True)
        require(max(rates)<.003,'Different predictions after export')
        result[key] = rates
    return result


def main(args):
    require(not args.out.exists() and len(args.families)==len(set(args.families)),'Use fresh unique trials')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    sources = (__file__,deploy.__file__,package.__file__,deploy.inference.__file__,
               bench.__file__,online.__file__,native.__file__,native.old.__file__,
               ref.__file__,packed.__file__,packed.live.fast.__file__)
    code = bench.driver.sources(sources)
    files = [prepare(args,s) for s in range(args.replicas)]
    if args.prepare:
        return
    with torch.inference_mode():
        _,data = sequence.splits(args.root,'v1.0-mini')
        frames = []
        for i in range(len(data.tokens)):
            f = data.current(i)
            frames.append(f._replace(rgb=f.rgb.pin_memory()))
        keys = [a+'_'+b for a in args.families for b in ('base','graph')]
        isolated = {}
        for key in keys:
            isolated[key] = memory(args,key,frames,files)
            print(key,isolated[key],flush=True)
        rows,counts,errors = [],[],[]
        for seed in range(args.replicas):
            trials,values,mismatch = profile(args,keys,data,frames,seed,files)
            rows.extend(trials)
            counts.append(values)
            errors.append(mismatch)
        cm = np.stack(counts,axis=1)
    controls = verify(data,keys,cm,files)
    times = bench.prev.b.statistics(rows)
    scenes = np.array(data.scenes)
    anchor = np.zeros(len(scenes),dtype=bool)
    anchor[list(data.anchors)] = True
    report = dict(code=code,controls=controls,time=times,memory=isolated,differences=errors,
                  exports=files,val=data.identity,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for item in times:
        require(item['steady']['observations']==158*args.replicas,'Timing population changed')
    require(code==bench.driver.sources(sources),'Model changed')
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'counts.npz',cm=cm,arms=keys,scenes=scenes,tokens=data.tokens,anchors=anchor)
    stats,details = [],[]
    for group,mask in [('all',slice(None))]+[(name,scenes==name) for name in np.unique(scenes)]:
        for key,field in zip(keys,cm):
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
    for name in ('root','out','store'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--families',nargs='+',choices=deploy.FAMILIES,default=['m1','prior'])
    p.add_argument('--weights',type=Path,default=Path('work_dirs'))
    p.add_argument('--replicas',type=int,choices=(1,2),default=2)
    p.add_argument('--prepare',action='store_true')
    main(p.parse_args())
