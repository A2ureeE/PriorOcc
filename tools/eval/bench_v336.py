"""Time causal RGB models under identical observed camera and odometry inputs."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import stream as online, sequence
from tools.eval import bench_v321 as prev, compare_v335 as history, stream_v278 as base

require,digest = history.require,history.digest
valid,driver = history.validate,history.driver
packed = online.packed
ARMS = ('m1_original','m1_limited','refit_original','refit_limited')
REF = Path('experiment_reports/v329/test')


class Matched(base.Stream):
    def step(self,rgb,inputs,seed=0):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'Wrong camera type')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        initial,cold = base.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None or self.seed!=seed:
            raise ValueError('Missing M1 history')
        with torch.autocast('cuda',dtype=torch.float16):
            frame = rgb.to(self.device,non_blocking=True)
            feature = base.t.cache.features(self.model,frame)
        grid,_ = self.grid(feature.float(),None,k,e,seed)
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        now = raw.float().softmax(-1).half().contiguous()
        pose = online.path(*inputs[2:],initial)
        pair = (now if cold else self.previous,now)
        label = base.t.kernel.predict(pair,pose,self.heads[seed],first=cold)
        self.previous,self.seed = now,seed
        return label


def get(args,arm,seed):
    if arm=='refit_limited':
        return online.Stream(args.source,seed=seed)
    if arm=='refit_original':
        return packed.Stream(args.source,seed=seed,prepared=True)
    require(arm in ('m1_original','m1_limited'),'Unknown benchmark')
    model = base.t.cache.ref.Reference(args.source).cuda().eval().requires_grad_(False)
    packed.preconvert(model.to(memory_format=torch.channels_last))
    return (Matched if arm=='m1_limited' else base.Stream)(model,'clock')


def release():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()/2**20


def memory(args,arm,frames):
    start = release()
    require(start<32.,'Excess tensors before independent measurement')
    runner = get(args,arm,0)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()/2**20
    torch.cuda.reset_peak_memory_stats()
    for frame in frames:
        label = runner.step(frame.rgb,online.inputs(frame),0)
        require(label.is_cuda and label.shape==(5,200,200,16),'Incomplete stream')
        del label
        torch.cuda.synchronize()
    return dict(empty=start,model=resident,peak=torch.cuda.max_memory_allocated()/2**20,
                reserved=torch.cuda.max_memory_reserved()/2**20,retained=torch.cuda.memory_allocated()/2**20,
                frames=len(frames))


def paired(args,data,frames,seed):
    release()
    streams = {key:get(args,key,seed) for key in ARMS}
    scoring = {key:valid.Delayed(len(frames),data.anchors,data.scenes) for key in streams}
    rng = np.random.default_rng(336+seed)
    rows = []
    for i,frame in enumerate(frames):
        geometry = online.inputs(frame)
        cold = i==0 or data.scenes[i]!=data.scenes[i-1]
        require(cold==(geometry[-1][1]==0.),'Bad scene boundary')
        outputs = {}
        for slot,arm in enumerate(rng.permutation(ARMS).tolist()):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = perf_counter()
            label = streams[arm].step(frame.rgb,geometry,seed)
            torch.cuda.synchronize()
            ms = (perf_counter()-start)*1.e3
            peak = torch.cuda.max_memory_allocated()
            require(label.shape==(5,200,200,16) and label.dtype==torch.uint8 and label.is_cuda,'Invalid labels')
            rows.append(dict(name=arm,seed=seed,slot=slot,frame=i,scene=data.scenes[i],
                             cold=cold,ms=ms,increment_mib=(peak-before)/2**20))
            outputs[arm] = label.cpu().numpy()
            del label
        y,mask = data.read(i)
        for key,output in outputs.items():
            scoring[key].score(i,output,y,mask)
        if not i%40:
            print('benchmark',seed,i,flush=True)
    return rows,np.stack([s.finish() for s in scoring.values()])

def check(cm,data):
    path = REF/'counts.npz'
    require(digest(path)==json.loads((REF/'record.json').read_text())['outputs']['counts'],
            'Changed v32.9 reference')
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(data.tokens,f['tokens'])
        np.testing.assert_array_equal(data.scenes,f['scenes'])
        np.testing.assert_array_equal(data.anchors,np.flatnonzero(f['anchors']))
        controls = {}
        for key,scores in zip(ARMS,cm):
            expected = f['cm'][list(f['arms']).index(key)]
            np.testing.assert_array_equal(scores.sum(-1),expected.sum(-1))
            diff = np.abs(scores.astype('i8')-expected).sum((1,2,3,4))//2
            rate = diff/expected.sum((1,2,3,4))
            require(max(rate)<.003,'Online prediction does not match raw control')
            controls[key] = dict(minimum=diff.tolist(),rate=rate.tolist())
    return dict(reference=digest(path),arms=controls)


def publish(args,data,cm,rows,report):
    out = args.out
    out.mkdir(parents=True)
    scenes = np.asarray(data.scenes)
    anchor = np.zeros(len(scenes),dtype=bool)
    anchor[list(data.anchors)] = True
    np.savez_compressed(out/'counts.npz',arms=ARMS,cm=cm,scenes=scenes,tokens=data.tokens,anchors=anchor)
    totals,details = [],[]
    for group,mask in [('all',slice(None))]+[(name,scenes==name) for name in np.unique(scenes)]:
        for key,counts in zip(ARMS,cm):
            summed = counts[:,mask].sum(1,dtype='i8')
            row,classes = valid.audit_v280.collect(key,group,summed)
            totals.append(row)
            details.extend(classes)
            if group=='all':
                print(key,*[round(row[q],5) for q in ('now','future','two','vru_now','vru_future')],flush=True)
    for name,values in [('timings',rows),('scores',totals),('classes',details)]:
        valid.audit_v280.dev.a.write(out/(name+'.csv'),values)
    report['outputs'] = {p.name:digest(p) for p in out.iterdir()}
    (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Use an empty directory')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    modules = (online,online.ego,online.twist,base,base.st,base.ev,base.t.kernel,base.t.cache.ref,
               prev,prev.b,packed,packed.fast,packed.live,packed.live.halo,packed.engine.fast,
               packed.engine.sparse,packed.route,packed.state,valid.audit_v280)
    files = (__file__,*(m.__file__ for m in modules))
    code = driver.sources(files)
    _,data = sequence.splits(args.root,'v1.0-mini')
    require(len(data.tokens)==162 and len(data.anchors)==138,'Incorrect replay')
    frames = []
    for i in range(len(data.tokens)):
        f = data.current(i)
        frames.append(f._replace(rgb=f.rgb.pin_memory()))
    print('staged',len(frames),flush=True)
    # Initialize all runtime kernels before evaluating the persistent footprint.
    for arm in ARMS:
        memory(args,arm,frames[:5])
    isolated = {}
    for arm in ARMS:
        isolated[arm] = memory(args,arm,frames)
        print('peak',arm,round(isolated[arm]['peak'],2),flush=True)
    rows,counts = [],[]
    for seed in range(2):
        trials,values = paired(args,data,frames,seed)
        rows.extend(trials)
        counts.append(values)
    cm = np.stack(counts,axis=1)
    control = check(cm,data)
    stats = prev.b.statistics(rows)
    report = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  source=digest(args.source),code=code,val=data.identity,control=control,
                  time=stats,memory=isolated,weights=digest(packed.ROOT/'record.json'),
                  baseline=digest(Path('experiment_reports/v277/m1clock/results.json')))
    for trial in stats:
        require(trial['steady']['observations']==316,'Missed timed frame')
        print('steady',trial['variant'],round(trial['steady']['per_second'],2),flush=True)
    require(code==driver.sources(files),'Inference code changed')
    publish(args,data,cm,rows,report)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
