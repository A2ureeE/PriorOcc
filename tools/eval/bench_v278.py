"""Paired streaming benchmark for the official M1 baseline and the current model."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import sys
from time import perf_counter
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v278 as use, cross_v273 as research
from tools.eval import bench_stream_v230 as b, audit_v211 as audit

x,t,c = use.x,use.t,use.x.c
digest,require = use.digest,use.require
DEFAULT = tuple(use.REGISTRY)


@torch.inference_mode()
def check(model,smoke):
    train,_ = x.f.labels.open_train()
    pyramid = use.taps.read('pyramid')
    stream = use.Stream(model,'prior')
    rows = []
    for j in ([2] if smoke else sorted(train.anchors)[::11]):
        base,k,e = c.frame(train,j)
        layer = pyramid[j].cuda()
        seed = int(j%2)
        mat = research.lift.obtain(model,lambda _,xyz:stream.prior(layer,xyz),base,k,e)
        w = x.o.flatten(mat.p)*mat.physical
        # The archive used one contended FP32 atomic accumulator per
        # capture. Compare its scale to independent FP64 sums as well
        # as reporting the end-to-end difference from those archives.
        xyz = t.space.frustum(k,e)
        total = lambda s:mat.p.flatten().index_select(0,s.depth).double().sum()
        scale = total(t.space.locations(xyz))/total(mat.sites)
        correction = scale.float()/mat.scale
        for keep in (False,True):
            method = 'keep' if keep else 'blind'
            ref,trace,_ = research.project(mat,method,'original')
            plan = research.repair.split(w,mat.z.softmax(1),x.o.flatten(mat.x),research.lift.VIEW,method)
            (bev,p,change,vec),cue = stream.grid(base,layer,k,e,seed,True,keep)
            legacy = float((ref-bev).norm()/ref.norm().clamp_min(1.e-30))
            ref = ref*correction[:,None,None,None]
            rel = float((ref-bev).norm()/ref.norm().clamp_min(1.e-30))
            support = float((p-w).abs().max())
            allocation = float((plan.amount-change).abs().max())
            context = float(((plan.vector-vec)*plan.amount.abs().sum(1,keepdim=True)).abs().max())
            raw = model.spatial(ref)[0]
            expected = stream.modules[seed].volume(raw,trace,2)
            test = use.ev.adjust(model.spatial(bev)[0],cue)
            same = use.ev.adjust(raw,cue)
            drift = float((same.float()-expected.float()).abs().max())
            posterior = float((test.float()-expected.float()).abs().mean())
            flips = int((test.argmax(-1)!=expected.argmax(-1)).sum())
            record = dict(method=method,j=int(j),seed=seed,support=support,allocation=allocation,
                          context=context,archived_scale=float(mat.scale),scale64=float(scale),legacy=legacy,
                          relative=rel,field_max=drift,posterior_mean=posterior,flips=flips)
            require(torch.isfinite(test).all() and support<1.e-6 and allocation<3.e-6 and context<5.e-5
                    and rel<5.e-5 and drift<.002 and posterior<2.e-6 and flips<65,
                    'Different inference: '+str(record))
            rows.append(record)
    print('projection, class contributions and decoder verified',len(rows),flush=True)
    return rows


def outside(labels,table,j):
    """Untimed static-world forecast for scoring a current-only estimator."""
    d,p = t.ego_motion.unpack(t.get_pose(table,j))
    if p is None:
        p = [np.linalg.matrix_power(t.fp.tr.fc.planar(d),k) for k in range(5)]
    return np.stack([labels[0]]+[t.fp.tr.fc.warp(labels[0],p[k]) for k in range(1,5)])


def isolated(model,arm,host,data,images):
    """Only one model, one configuration family, one frame in flight."""
    gc.collect()
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    stream = use.Stream(model,arm)
    for j in range(3):
        host.copy_(images[j])
        inputs = use.observations(data.geometry,j,arm)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        labels = stream.step(host,inputs)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del labels
    return dict(model_mib=start/2**20,peak_mib=peak/2**20,retained_mib=torch.cuda.memory_allocated()/2**20)


def compare(out,arm,order):
    folder,_,_ = use.report(arm)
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
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'Use empty benchmark folder')
    model,_ = c.models(args.source)
    checked = check(model,args.smoke)
    model.to(memory_format=torch.channels_last)
    data,(labels,masks),images = b.split()
    host = torch.empty_like(images[0],pin_memory=True)
    memory = {a:isolated(model,a,host,data,images) for a in args.arms}
    streams = {a:use.Stream(model,a) for a in args.arms}
    order = list(range(3 if args.smoke else len(data.ids)))
    modes = {a:(['static'] if a=='single' else ['fitted0','fitted1']) for a in args.arms}
    counts = {a:np.zeros((len(modes[a]),len(order),5,18,18),np.int32) for a in args.arms}
    rows = []
    for seed in t.SEEDS:
        rng = np.random.default_rng(278+seed)
        for stream in streams.values():
            stream.reset()
        for j in order:
            host.copy_(images[j])
            cold = j==0 or data.scenes[j]!=data.scenes[j-1]
            for slot,name in enumerate(rng.permutation(list(streams)).tolist()):
                if seed>=len(modes[name]):
                    continue
                stream = streams[name]
                inputs = use.observations(data.geometry,j,name)
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                live = stream.step(host,inputs,seed)
                torch.cuda.synchronize()
                elapsed = 1.e3*(perf_counter()-start)
                peak = torch.cuda.max_memory_allocated()
                if seed==0:
                    rows.append(dict(name=name,slot=slot,frame=j,scene=str(data.scenes[j]),cold=cold,ms=elapsed,
                                     increment_mib=(peak-before)/2**20))
                length = 1 if name=='single' else 5
                require(live.shape==(length,200,200,16) and live.is_cuda and int(live.max())<18,
                        'Invalid output')
                if length==5:
                    now = stream.previous
                    require(torch.isfinite(now).all() and (now.float().sum(-1)-1.).abs().max()<.001,
                            'Invalid posterior')
                    del now
                pred = live.cpu().numpy()
                if length==1:
                    pred = outside(pred,data.geometry,j)
                for k in range(5 if j in data.anchors else 1):
                    t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
                    i = data.ids[j+k]
                    counts[name][seed,j,k] = t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),pred[k])
                del live,pred
            if j%40==0:
                print('frame',seed,j,flush=True)
    summary = b.statistics(rows)
    for record in summary:
        name = record['variant']
        out = args.out/name
        out.mkdir(parents=True)
        values = c.summarize(out,counts[name],data,order,modes[name])
        errors = compare(out,name,order)
        report = dict(metrics=values,smoke=args.smoke,counts=digest(out/'counts.npz'),reference=streams[name].metadata,
                      timings=record,memory=memory[name],minimum_histogram_difference=errors,
                      timed_grids=1 if name=='single' else 5)
        (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(name,round(record['steady']['per_second'],2),*[round(np.mean([m[k] for m in values.values()]),4)
                  for k in ('now','future_mean','two_seconds')],round(memory[name]['peak_mib'],2),flush=True)
    audit.write(args.out/'verified.csv',checked)
    audit.write(args.out/'timings.csv',rows)
    files = [Path(k.__file__) for k in (b,use,use.st,use.fast,use.ev,use.ev.old,use.taps,x.tr,t.kernel,research)]+[
        Path(__file__),args.out/'timings.csv',args.out/'verified.csv',use.dev.classifier.OUT]
    manifest = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),smoke=args.smoke,
                    frames=len(order),timed_seed=0,separate_replays=True,precision='fp16_fp32',timing=summary,
                    memory=memory,inputs={p.name:digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',default=DEFAULT,choices=DEFAULT)
    p.add_argument('--smoke',action='store_true')
    assess(p.parse_args())
