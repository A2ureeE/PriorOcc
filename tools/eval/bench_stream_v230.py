"""Randomly interleaved online replay from host RGB to five dense GPU predictions.

Timings include one transfer, the real camera encoder and all spatial work.
Both seed heads are scored. Only seed zero is timed. JPEG decoding, resize
and scoring are deliberately outside the timer.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v230 as st

t,c,digest,require = st.t,st.c,st.digest,st.require
DEFAULT = ('top2.fp32','top2.fp16','top2.bf16','native.fp16','all_restore.fp16','trim_ground.fp16')


def split():
    pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    seq = t.table.open_geometry('test')
    ids = t.train.b.scene_split(pack['scenes'],5)[1]
    scenes,anchors = t.fp.tr.fc.chronology(pack,ids)
    require(len(ids)==162 and len(anchors)==138 and list(scenes)==list(seq['scenes']) and
            all(Path(pack['gt_paths'][i]).parent.name==token for i,token in zip(ids,seq['tokens'])),
            'Unmatched input images and evaluation masks')
    data = SimpleNamespace(ids=ids,anchors=set(anchors),scenes=scenes,geometry=seq)
    return data,t.train.score_targets(pack,ids),t.table.images('test')


def statistics(rows):
    result = []
    for variant in dict.fromkeys(r['name'] for r in rows):
        seen = [r for r in rows if r['name']==variant]
        item = dict(variant=variant)
        for part in ('all','steady'):
            trials = [r for r in seen if part=='all' or not r['cold']]
            x = np.asarray([r['ms'] for r in trials])
            require(np.isfinite(x).all() and min(x)>0,'Invalid timings')
            item[part] = dict(observations=len(x),median=float(np.median(x)),p90=float(np.quantile(x,.9)),
                              mean=float(x.mean()),per_second=float(1.e3/x.mean()),
                              extra_peak_mib=float(max(r['increment_mib'] for r in trials)))
        result.append(item)
    return result


def compare(out,tag,order):
    base,info = st.report(tag.split('.')[0])
    with np.load(base/'counts.npz',allow_pickle=False) as old,np.load(out/'counts.npz',allow_pickle=False) as fresh:
        for k in ('tokens','scenes','indices','anchor'):
            np.testing.assert_array_equal(old[k][order],fresh[k])
        error = {}
        for j,key in enumerate(fresh['modes']):
            prev = old['cm'][list(old['modes']).index(key),order].astype(np.int64)
            now = fresh['cm'][j]
            np.testing.assert_array_equal(prev.sum(-1),now.sum(-1))
            error[str(key)] = float(np.abs(now-prev).sum()/2/now.sum())
    if tag.endswith('.fp32'):
        require(max(error.values())<1.e-3,'RGB did not reproduce the reference')
    return error


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and len(args.modes)==len(set(args.modes)),'Use distinct trial names and a fresh path')
    model,heads = c.models(args.source)
    del heads
    model.to(memory_format=torch.channels_last)
    data,(labels,masks),images = split()
    all_modes = {k:st.CameraStream(model,*k.split('.')) for k in args.modes}
    order = list(range(3 if args.smoke else len(data.ids)))
    methods = ['fitted0','fitted1']
    cm = {name:np.zeros((2,len(order),5,18,18),np.int32) for name in all_modes}
    host = torch.empty_like(images[0],pin_memory=True)
    def prime(j):
        host.copy_(images[j])
        return st.observations(data.geometry,j)
    for r in range(2):
        for j in range(3):
            calibration = prime(j)
            for stream in all_modes.values():
                stream.step(host,calibration)
            torch.cuda.synchronize()
    for s in all_modes.values():
        s.reset()
    persistent_mib = torch.cuda.memory_allocated()/2**20
    rng = np.random.default_rng(230)
    rows = []
    for j in order:
        calibration = prime(j)
        cold = j==0 or data.scenes[j]!=data.scenes[j-1]
        for slot,name in enumerate(rng.permutation(list(all_modes)).tolist()):
            stream = all_modes[name]
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            first,pair,pose,reset = stream.step(host,calibration)
            torch.cuda.synchronize()
            dt = 1.e3*(time.perf_counter()-start)
            peak = torch.cuda.max_memory_allocated()
            require(cold==reset and tuple(first.shape)==(5,200,200,16)
                    and torch.isfinite(pair[1]).all().item() and
                    (pair[1].float().sum(-1)-1.).abs().max()<1.e-3,'Bad precision or scene cut')
            rows.append(dict(name=name,frame=j,scene=str(data.scenes[j]),slot=slot,cold=cold,ms=dt,
                             increment_mib=(peak-before)/2**20,all_streams_mib=peak/2**20))
            second = t.kernel.predict(pair,pose,stream.heads[1],first=cold)
            values = [first.cpu().numpy(),second.cpu().numpy()]
            for k in range(5 if j in data.anchors else 1):
                t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
                i = data.ids[j+k]
                gt,mask = labels[i].numpy(),masks[i].numpy()
                for q in range(2):
                    cm[name][q,j,k] = t.mini_scores.confusion(gt,mask,values[q][k])
            del first,second,pair,values
        if j%30==0:
            print('Chronological frame',j,flush=True)
    summary = statistics(rows)
    for item in summary:
        key = item['variant']
        out = args.out/key
        out.mkdir(parents=True)
        metrics = c.summarize(out,cm[key],data,order,methods)
        errors = compare(out,key,order)
        rec = dict(metrics=metrics,smoke=args.smoke,counts=digest(out/'counts.npz'),
                   stream=all_modes[key].metadata,minimum_histogram_difference=errors,timings=item)
        (out/'results.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(key,*(round(item['steady'][k],3) for k in ('median','p90','per_second','extra_peak_mib')),
              *[round(np.mean([m[k] for m in metrics.values()]),3) for k in ('now','future_mean','two_seconds')])
    path = args.out/'timings.csv'
    with path.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    files = [Path(__file__),Path(st.__file__),Path(c.__file__),Path(t.kernel.__file__),
             Path(t.table.__file__),path]
    report = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  channels_last=True,tf32=False,frames=len(order),persistent_mib=persistent_mib,
                  seeds=[0,1],timed_seed=0,smoke=args.smoke,chronological=True,
                  timing=summary,hashes={p.name:digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=DEFAULT)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
