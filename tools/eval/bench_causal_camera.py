"""Compare six-camera JPEG ingestion under one frozen, causal RGB model.

Every result uses only the current frame and stream state. The overlap mode
submits a CPU decode for the next queued set of files while processing the
current image. Its inter-output time is throughput, not single-frame latency.
Verification tensors are kept identically on the GPU up to the clip boundary.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_camera_ingest as io

live = io.live
MODES = ('reference','direct','overlap')


def order_for(scene):
    return tuple(itertools.permutations(MODES))[scene%6]


def read_frames(mode,reader,pool,files,clock=time.perf_counter):
    if mode not in MODES or not files:
        raise ValueError('Expected nonempty clips and a known camera mode')
    ticket = None
    for j,paths in enumerate(files):
        if ticket is not None:
            started,prev = ticket
            data = reader.collect(prev)
            ticket = None
        else:
            started = clock()
            data = io.reference(pool,paths) if mode=='reference' else reader(paths)
        if mode=='overlap' and j+1<len(files):
            ticket = (clock(),reader.submit(files[j+1]))
        yield started, data


def evaluate_clip(mode,model,reader,pool,clip,records,times,pack):
    files = [io.paths(records[i]) for i in clip]
    frames = read_frames(mode,reader,pool,files)
    results, timing, cpu = [], [], []
    model.reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    last = time.perf_counter()
    for j,i in enumerate(clip):
        start,images = next(frames)
        cpu.append(images)
        delta = pack['prev2cur'][i].numpy() if j else None
        dt = times[i]-times[i-1] if j else None
        out = model.push_pixels(images,pack['s2e'][i],pack['K'][i],delta,elapsed=dt)
        torch.cuda.synchronize()
        now = time.perf_counter()
        if out.shape!=(5,200,200,16) or out.dtype!=torch.uint8:
            raise ValueError('Unexpected student output')
        results.append(out)
        timing.append(dict(frame=i,measured=j>=2,mode=mode,latency_ms=1000*(now-start),
                           interval_ms=1000*(now-last)))
        last = now
        del out
    high = torch.cuda.max_memory_allocated()/2**20
    digest = hashlib.sha256()
    for data in cpu:
        digest.update(memoryview(data.numpy()))
    return timing,high,digest.hexdigest(),[out.cpu().numpy() for out in results]


def summary(rows):
    result = {}
    for mode in MODES:
        r = [x for x in rows if x['mode']==mode and x['measured']]
        interval = [x['interval_ms'] for x in r]
        if not r or any(v<=0 or not np.isfinite(v) for v in interval):
            raise ValueError('Expected finite positive inter-frame times')
        result[mode] = dict(n=len(r),latency=live.seg.latency([x['latency_ms'] for x in r]),
                            interval=live.seg.latency(interval),fps=float(1000/np.mean(interval)))
    return result


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    live.seg.cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = live.bench.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    records = live.seg.source.build_index()
    if [x['gt_path'] for x in records]!=pack['gt_paths']:
        raise ValueError('Unexpected sample identities')
    meta = json.loads(args.routes.read_text())
    live.bench.verify_fold(args.checkpoint,5)
    live.stream.check_inputs(meta,pack)
    times = live.stream.frame_times(pack)
    model = live.stream.Stream(live.seg.source.CKPT_PATH,args.checkpoint,args.routes,'fixed_flux')
    live.check_mode(meta['model'],'rgb',model.model.requires_prior)
    groups = io.clips(records,args.count)
    labels = MODES+('repeat',) if args.repeat_reference else MODES
    digests = {m:hashlib.sha256() for m in labels}
    diffs = {m:np.zeros(5,np.int64) for m in labels}
    alloc = dict.fromkeys(MODES,0.)
    frames, orders = [], []
    with io.fast.CameraReader() as reader,ThreadPoolExecutor(max_workers=6) as pool:
        for g,clip in enumerate(groups):
            arms,inputs = {},{}
            orders.append(order_for(g))
            for mode in orders[-1]:
                rows,peak,inputs[mode],arms[mode] = evaluate_clip(
                    mode,model,reader,pool,clip,records,times,pack)
                frames.extend(rows)
                alloc[mode] = max(alloc[mode],peak)
            if args.repeat_reference:
                # The original path, again. Keep this out of the timed comparison.
                _,_,inputs['repeat'],arms['repeat'] = evaluate_clip(
                    'reference',model,reader,pool,clip,records,times,pack)
            if len(set(inputs.values()))!=1:
                raise ValueError(f'Changed input pixels on clip {g}')
            for mode,outputs in arms.items():
                for ref,out in zip(arms['reference'],outputs):
                    digests[mode].update(memoryview(np.ascontiguousarray(out)))
                    diffs[mode] += (ref!=out).sum((1,2,3))
            del arms
    report = dict(model=meta['model'],seed=meta['seed'],checkpoint_sha256=meta['sha256'],
                  routes_sha256=hashlib.sha256(args.routes.read_bytes()).hexdigest(),
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  protocol=__doc__.strip(),train_clips=len(groups),frames=sum(map(len,groups)),
                  warmups_per_clip=2,measured_per_clip=args.count,order=orders,changed_rgb_values=0,
                  checked_voxels_per_mode=sum(map(len,groups))*5*200*200*16,
                  differences_per_horizon={m:v.tolist() for m,v in diffs.items()},
                  labels_sha256={m:v.hexdigest() for m,v in digests.items()},
                  peak_mib_including_verification=alloc,stats=summary(frames),raw=frames)
    with args.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    print(report['stats'], report['differences_per_horizon'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint',type=Path,required=True)
    cli.add_argument('--routes',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--count',type=int,default=6)
    cli.add_argument('--repeat-reference',action='store_true',
                     help='Also quantify repeated-inference differences with unchanged preprocessing')
    run(cli.parse_args())
