"""Time complete six-view RGB decode to 3D + 4D labels, with and without a live prior.

One process per mode. Use the same train clips. Images are decoded only once
and reused by the two encoders. Synchronization is at frame boundaries.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.eval import bench_local_segformer as seg
from tools.eval import stream_priorocc as stream

read = runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'))['load_segmentation']
bench = seg.bench


def clips(scenes, ids, count):
    for scene in sorted({scenes[i] for i in ids}):
        clip = [i for i in ids if scenes[i] == scene][:count+2]
        if len(clip)!=count+2 or not np.all(np.diff(clip)==1):
            raise ValueError('Each scene needs consecutive keyframes and two warmups')
        yield clip


def resize_rgb(im):
    return np.array(im.resize((704,256),Image.BILINEAR))


def live_histogram(logits, height, width):
    """Equivalent to argmax, OpenCV nearest to original, PIL nearest to 704x256.

    Map to label IDs on device. Count pixels within each feature cell, then
    exclude the same invalid/legacy IDs as the cached reference.
    """
    pred = logits.argmax(1)
    def index(src, raw, size):
        # PIL at exact half-way boundaries may vary across versions.
        pixel = torch.arange(size, device=pred.device)
        raw_i = ((2*pixel+1)*raw)//(2*size)
        return raw_i*src//raw
    y = index(pred.size(1),height,256)
    x = index(pred.size(2),width,704)
    lookup = torch.as_tensor(seg.CURRENT, device=pred.device, dtype=torch.long)
    cls = lookup[pred[:,y[:,None],x[None,:]]].clamp_max(17)
    ids = cls.reshape(6,16,16,44,16).transpose(2,3).reshape(6,16,44,256)
    hist = torch.zeros(6,16,44,18,device=pred.device)
    hist.scatter_add_(-1,ids,torch.ones_like(ids,dtype=torch.float32))
    counts = hist[...,:17].permute(0,3,1,2)
    return bench.pv7.mapped_cityscapes(counts * (counts.sum(1,keepdim=True)>2))


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    seg.cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = bench.input_cache(args.cache, mmap=True)
    train, _ = bench.scene_split(pack['scenes'], 5)
    records = seg.source.build_index()
    if [r['gt_path'] for r in records] != pack['gt_paths']:
        raise ValueError('Frame identity mismatch')
    meta = json.loads(args.routes.read_text())
    bench.verify_fold(args.checkpoint,5)
    stream.check_inputs(meta, pack)
    model = stream.Stream(seg.source.CKPT_PATH, args.checkpoint, args.routes, 'fixed_flux')
    if (model.model.requires_prior != (args.mode!='rgb') or meta['model'] in bench.LAYOUT_STUDENTS
            or meta['model'] not in ('Real_v97_prior','Real_v90_early','Real_v97_both')):
        raise ValueError('Select a v9.0 RGB or v9.7 direct-prior checkpoint')
    if args.mode=='online':
        teacher, processor, version = seg.local_model(args)
    times = stream.frame_times(pack)
    durations, raw = [], []
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for clip in clips(pack['scenes'],train,args.count):
            for j, i in enumerate(clip):
                delta = pack['prev2cur'][i].numpy() if j else None
                dt = times[i]-times[i-1] if j else None
                cams = records[i]['cams']
                torch.cuda.synchronize()
                start = time.perf_counter()
                images = list(pool.map(seg.read_rgb,[(c['img_path'],) for c in cams]))
                rgb = stream.normalized(torch.from_numpy(np.stack(list(pool.map(resize_rgb,images)))),'cuda')
                pts = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
                prior = None
                if args.mode=='mmap':
                    prior = bench.external_input(model.model,pack,i,'cuda')
                elif args.mode=='png':
                    inputs = np.stack(list(pool.map(read,[c['seg_path'] for c in cams])))
                    prior = bench.pv7.mapped_cityscapes(torch.from_numpy(inputs).cuda())
                elif args.mode=='online':
                    pixels = processor(images=images,return_tensors='pt')['pixel_values'].cuda()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits = teacher(pixel_values=pixels).logits
                    prior = live_histogram(logits,*images[0].size[::-1])
                    del logits,pixels
                prediction = model.push(rgb,pts,delta,prior,elapsed=dt)
                torch.cuda.synchronize()
                ms = (time.perf_counter()-start)*1000
                if prediction.shape!=(5,200,200,16):
                    raise ValueError('Expected joint output')
                if args.mode=='png':
                    torch.testing.assert_close(prior,bench.external_input(model.model,pack,i,'cuda'))
                if j>=2:
                    durations.append(ms)
                    raw.append(dict(frame=i,ms=ms))
                del prediction, prior, pts, rgb
    report = dict(mode=args.mode,model=meta['model'],seed=meta['seed'],checkpoint_sha256=meta['sha256'],
                  timing='Six JPEGs to GPU current and four future labels, including preprocessing, transfers, '
                         'computed frustum and synchronized readout. Two warmups per training scene. No output copy.',
                  online='SegFormer-B2 native BF16 with GPU pooling' if args.mode=='online' else None,
                  gpu=torch.cuda.get_device_name(),frames=len(durations),latency=seg.latency(durations),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,raw=raw)
    with args.out.open('x') as f:
        json.dump(report,f,indent=2)
        f.write('\n')
    print(report['mode'],report['latency'],report['peak_allocated_mib'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['rgb','png','mmap','online'],required=True)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--routes',type=Path,required=True)
    ap.add_argument('--count',type=int,default=6)
    ap.add_argument('--out',type=Path,required=True)
    ap.set_defaults(config=seg.CONFIG,weights=seg.WEIGHTS,transformers_site=seg.SITE,device=torch.device('cuda'))
    run(ap.parse_args())
