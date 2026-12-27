"""Interleaved temporal-readout trials including descriptor creation on real camera streams."""
from argparse import ArgumentParser
from itertools import permutations
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import certified_v188 as fast, rgb_archive as ar, replay_v169 as ref

base,full = ref.base,fast.full
METHODS = ('dense','free','joint')
ORDERS = tuple(permutations(METHODS))


def summary(rows):
    result = {}
    for key in METHODS:
        selected = [r for r in rows if r['method']==key]
        ms = np.array([r['elapsed_ms'] for r in selected])
        baseline = np.array([r['elapsed_ms'] for r in rows if r['method']=='dense'])
        solved = [sum(r[f'solved_{k}'] for r in selected) for k in range(5)]
        count = sum(r['voxels_per_time'] for r in selected)
        result[key] = dict(hot=len(ms),compared=count*5,solved=solved,solved_ratio=np.divide(solved,count).tolist(),
                           ms=float(ms.mean()),median_ms=float(np.median(ms)),p90_ms=float(np.quantile(ms,.9)),
                           peak_extra_bytes=max(r['peak_extra_bytes'] for r in selected),
                           cache_bytes=max(r['cache_bytes'] for r in selected),
                           wins=int((ms<baseline).sum()),savings_ms=float((baseline-ms).mean()))
    return result


def compare(pred,y):
    if not torch.equal(pred,y):
        bad = (pred!=y)
        where = torch.nonzero(bad)[0].tolist()
        raise ValueError(f'Different labels {int(bad.sum())}, first {where}')


def run_method(method,pair,motion,cfg,params,cache):
    if method=='dense':
        return full.predict(pair,motion,cfg,first=False),None
    joint = method=='joint'
    descr = fast.describe(pair[1],params,joint)
    return fast.predict(pair,motion,params,(cache[method],descr),joint),descr


def debug(pair,motion,params,old,new,joint,reference):
    pred,counts,work,before = fast.predict(pair,motion,params,(old,new),joint,debug=True)
    compare(pred,reference)
    n = work.shape[1]
    sizes = counts.tolist()
    if any(size<0 or size>n for size in sizes):
        raise ValueError('Invalid pending count')
    # The mask also checks that no pending index occurs twice.
    pending = torch.zeros((5,n),dtype=torch.bool,device=pred.device)
    for k,size in enumerate(sizes):
        pending[k].scatter_(0,work[k,:size].long(),True)
    if not torch.equal(pending.sum(1),counts.long()):
        raise ValueError('Duplicate or missing positions')
    if ((reference!=before).view(5,-1)&~pending).any():
        raise ValueError('Invalid early decision')
    return [n-size for size in sizes]


@torch.inference_mode()
def run(seed,pack,groups,files,entries,quick):
    state,meta = ref.checkpoint('reflect',seed)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval().cuda()
    cfg = full.prepare(model.head)
    params = fast.prepare(cfg)
    records = []
    count = 0
    for duo in groups:
        for seq in duo:
            prev = None
            cache = {}
            scene = pack['scenes'][seq[0]]
            for j,i in enumerate(seq):
                row = base.window(i,entries,files)
                if bool(row['image_valid'][0])!=(prev is not None) or bool(row['gaps'][0]>0)!=(j>=2):
                    raise ValueError('Incorrect scene reset or ego history')
                rgb = ar.adapter.normalize_views(row['rgb'][None,-1],'cuda')
                points = ar.adapter.frustum(row['s2e'][None,-1],row['K'][None,-1],'cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    feat = model.encoder.encode(rgb,return_scales=False)
                now = model.spatial.forward_frame(feat,None,points)[0][0].float().softmax(-1).half().contiguous()
                if not torch.isfinite(now).all() or now.shape!=(200,200,16,18):
                    raise ValueError('Invalid model output')
                if prev is None:
                    cache = {m:fast.describe(now,params,m=='joint') for m in METHODS[1:]}
                    prev = now
                    continue
                pair = (prev,now)
                motion = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(),row['gaps'].numpy(),'acceleration')
                          if j>=2 else row['prev2cur'][-1].numpy())
                if not count:
                    for _ in range(3):
                        for method in METHODS:
                            run_method(method,pair,motion,cfg,params,cache)
                result,temp,stats = {},{},{}
                for order,method in enumerate(ORDERS[(count+3*seed)%len(ORDERS)]):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start_mem = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    result[method],temp[method] = run_method(method,pair,motion,cfg,params,cache)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter()-start)*1.e3
                    stats[method] = dict(seed=seed,scene=scene,anchor=int(i),method=method,order=order,
                                         elapsed_ms=elapsed,peak_extra_bytes=torch.cuda.max_memory_allocated()-start_mem,
                                         cache_bytes=0 if method=='dense' else temp[method].nbytes,
                                         voxels_per_time=now.numel()//18)
                for method in METHODS:
                    compare(result[method],result['dense'])
                    solved = [0]*5 if method=='dense' else debug(pair,motion,params,cache[method],temp[method],
                                                                 method=='joint',result['dense'])
                    records.append({**stats[method],**{f'solved_{k}':n for k,n in enumerate(solved)}})
                prev,cache = now,temp
                del result,pair
                count += 1
                if quick and count==6:
                    return records,meta['sha256']
            print(seed,scene,count,flush=True)
    if count!=158:
        raise ValueError(f'Expected 158 warm frames, received {count}')
    return records,meta['sha256']


def main():
    p = ArgumentParser()
    p.add_argument('--quick',action='store_true')
    p.add_argument('--out',type=Path)
    opts = p.parse_args()
    out = opts.out or Path('work_dirs/v188_quick' if opts.quick else 'experiment_reports/v188')
    if out.exists():
        raise FileExistsError(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,groups,ids,files,entries = base.load_split()
    for shard in json.loads(base.MANIFEST.read_text())['shards']:
        if shard['phase']=='test' and base.digest(ar.ROOT/shard['name'])!=shard['sha256']:
            raise ValueError('Changed input shard')
    rows,states = [],[]
    for seed in range(1 if opts.quick else 2):
        rec,state = run(seed,pack,groups,files,entries,opts.quick)
        rows.extend(rec)
        states.append(state)
    report = dict(quick=opts.quick,models=states,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                  triton=triton.__version__,times_seconds=[0,.5,1,1.5,2],differences=0,
                  manifest=base.digest(base.MANIFEST),summary=summary(rows),
                  sources={x.name:base.digest(x) for x in map(Path,(__file__,full.__file__,fast.__file__))})
    out.mkdir(parents=True,exist_ok=False)
    with (out/'timings.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':
    main()
