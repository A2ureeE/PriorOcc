"""Time complete six-view RGB decode to 3D + 4D labels, with and without a live prior.

One process per mode. Use the same train clips. Images are decoded only once
and reused by the two encoders. Synchronization is at frame boundaries.
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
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
LIVE_MODES = ('online', 'shared', 'compact')


def check_mode(name, mode, requires_prior):
    """Do not load an inference-time teacher for a training-only comparison."""
    direct = name in bench.PRIOR_INPUTS
    rgb = name in ('Real_v90_early','Real_v96_both') + bench.CAMERA_STUDENTS + bench.SCALE_STUDENTS + bench.FIRST_STUDENTS
    if (not (direct or rgb or name in bench.V9_TEACHER + bench.CITY_STUDENTS + bench.TRANSFER_STUDENTS)
            or direct != requires_prior or direct != (mode != 'rgb')):
        raise ValueError('Select the RGB control or a direct-prior checkpoint')


def prior_pixels(mode, images, processor, rgb):
    """Use the same decoded RGBs, optionally sharing normalization and resize."""
    if mode=='online':
        return processor(images=images,return_tensors='pt')['pixel_values'].to(rgb.device)
    if mode not in ('shared','compact'):
        raise ValueError('Unknown online preprocessing')
    if (not np.allclose(processor.image_mean,[.485,.456,.406]) or
            not np.allclose(processor.image_std,[.229,.224,.225]) or
            not np.isclose(processor.rescale_factor,1./255) or
            not processor.do_normalize or not processor.do_rescale):
        raise ValueError('RGB and prior normalization must match')
    if mode=='shared':
        return rgb
    # Approximate the native camera aspect ratio. Only the external encoder
    # sees this size. RGB occupancy inputs and camera intrinsics stay fixed.
    return torch.nn.functional.interpolate(rgb,(256,448),mode='bilinear',align_corners=False)


def clips(scenes, ids, count):
    for scene in sorted({scenes[i] for i in ids}):
        clip = [i for i in ids if scenes[i] == scene][:count+2]
        if len(clip)!=count+2 or not np.all(np.diff(clip)==1):
            raise ValueError('Each scene needs consecutive keyframes and two warmups')
        yield clip


def resize_rgb(im):
    return np.array(im.resize((704,256),Image.BILINEAR))


@lru_cache(maxsize=8)
def sampling_index(src, raw, size, device):
    # Compute the exact index used by the original two resizers once, including
    # PIL boundary rounding. Only the integer map is retained on device.
    ramp = np.arange(src, dtype=np.int32)[None, :]
    ids = seg.cv2.resize(ramp, (raw, 1), interpolation=seg.cv2.INTER_NEAREST)
    pixels = np.array(Image.fromarray(ids).resize((size, 1), Image.NEAREST))
    return torch.as_tensor(pixels[0], dtype=torch.long, device=device)


def live_histogram(logits, height, width, *, layout=False):
    """Match argmax, OpenCV nearest to original, PIL nearest to 704x256.

    Map to label IDs on device. Count pixels within each feature cell, then
    exclude the same invalid/legacy IDs as the cached reference.
    """
    pred = logits.argmax(1)
    if len(pred) != 6:
        raise ValueError('Expected all six views')
    y = sampling_index(pred.size(1),height,256,pred.device)
    x = sampling_index(pred.size(2),width,704,pred.device)
    # Match the cached order of thresholding, quantization and filtering.
    lookup = torch.as_tensor(seg.LEGACY, device=pred.device, dtype=torch.long)
    cls = lookup[pred[:,y[:,None],x[None,:]]].clamp_max(17)
    ids = cls.reshape(6,16,16,44,16).transpose(2,3).reshape(6,16,44,256)
    hist = torch.zeros(6,16,44,18,device=pred.device)
    hist.scatter_add_(-1,ids,torch.ones_like(ids,dtype=torch.float32))
    counts = hist[...,:17]
    total = counts.sum(-1,keepdim=True)
    q = torch.where(total>2, counts / total.clamp_min(1.), 0.).half().permute(0,3,1,2)
    q = bench.pv7.mapped_cityscapes(q)
    if not layout:
        return q
    counts[...,8:10] = 0.
    xy = (torch.arange(16,device=pred.device)-7.5)/16.
    offsets = []
    for coords in (xy.repeat(16),xy.repeat_interleave(16)):
        t = torch.zeros_like(hist).scatter_add_(-1,ids,coords.expand_as(ids))[...,:17]
        t[...,8:10] = 0.
        delta = t / counts.clamp_min(1.) - t.sum(-1,True) / counts.sum(-1,True).clamp_min(1.)
        offsets.append(torch.where(counts>0,delta,0.))
    return bench.pack_prior(q,torch.stack(offsets,-2).half())


@torch.inference_mode()
def run(args, audit=None):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    seg.cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = bench.input_cache(args.cache, mmap=True)
    train, dev = bench.scene_split(pack['scenes'], 5)
    if audit is None:
        groups = clips(pack['scenes'],train,args.count)
    else:
        groups = audit.begin(pack,dev)
    records = seg.source.build_index()
    if [r['gt_path'] for r in records] != pack['gt_paths']:
        raise ValueError('Frame identity mismatch')
    meta = json.loads(args.routes.read_text())
    bench.verify_fold(args.checkpoint,5)
    stream.check_inputs(meta, pack)
    model = stream.Stream(seg.source.CKPT_PATH, args.checkpoint, args.routes, 'fixed_flux')
    layout = meta['model'] in bench.LAYOUT_STUDENTS
    check_mode(meta['model'], args.mode, model.model.requires_prior)
    if args.mode in LIVE_MODES:
        teacher, processor, version = seg.local_model(args)
    times = stream.frame_times(pack)
    durations, raw, prior_errors = [], [], []
    digest = hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for clip in groups:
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
                    inputs = list(pool.map(lambda c:read(c['seg_path'],with_layout=layout),cams))
                    if layout:
                        inputs, offsets = zip(*inputs)
                    prior = bench.pv7.mapped_cityscapes(torch.from_numpy(np.stack(inputs)).cuda())
                    if layout:
                        prior = bench.pack_prior(prior,torch.from_numpy(np.stack(offsets)).cuda())
                elif args.mode in LIVE_MODES:
                    pixels = prior_pixels(args.mode,images,processor,rgb)
                    resolution = list(pixels.shape[-2:])
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits = teacher(pixel_values=pixels).logits
                    prior = live_histogram(logits,*images[0].size[::-1],layout=layout)
                    del logits,pixels
                prediction = model.push(rgb,pts,delta,prior,elapsed=dt)
                torch.cuda.synchronize()
                ms = (time.perf_counter()-start)*1000
                if prediction.shape!=(5,200,200,16):
                    raise ValueError('Expected joint output')
                if args.mode=='png':
                    ref = bench.external_input(model.model,pack,i,'cuda')
                    torch.testing.assert_close(prior,ref)
                    prior_errors.append(float((prior[:,:17]-ref[:,:17]).abs().sum(1).mean()))
                    del ref
                if args.mode in LIVE_MODES:
                    ref = bench.external_input(model.model,pack,i,'cuda')
                    prior_errors.append(float((prior[:,:17]-ref[:,:17]).abs().sum(1).mean()))
                    del ref
                if j>=2:
                    durations.append(ms)
                    raw.append(dict(frame=i,ms=ms))
                    # Outside the timing interval, compare the complete label
                    # sequence of PNG inputs and packed histograms byte for byte.
                    digest.update(memoryview(prediction.contiguous().cpu().numpy()))
                if audit is not None:
                    audit.observe(i,prediction)
                del prediction, prior, pts, rgb
    report = dict(mode=args.mode,model=meta['model'],seed=meta['seed'],checkpoint_sha256=meta['sha256'],
                  measured_labels_sha256=digest.hexdigest(),
                  timing='Six JPEGs to GPU current and four future labels, including preprocessing, transfers, '
                         'computed frustum and synchronized readout. Two warmups per training scene. No output copy.',
                  online='SegFormer-B2 BF16 with GPU pooling' if args.mode in LIVE_MODES else None,
                  segmentation_hw=resolution if args.mode in LIVE_MODES else None,
                  prior_mean_cell_l1_vs_png=float(np.mean(prior_errors)) if prior_errors else None,
                  gpu=torch.cuda.get_device_name(),frames=len(durations),latency=seg.latency(durations),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,raw=raw)
    if audit is not None:
        report['timing'] = report['timing'].replace('training scene','development scene')
        report['evaluation'] = audit.finish()
    with args.out.open('x') as f:
        json.dump(report,f,indent=2)
        f.write('\n')
    print(report['mode'],report['latency'],report['peak_allocated_mib'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['rgb','png','mmap',*LIVE_MODES],required=True)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--routes',type=Path,required=True)
    ap.add_argument('--count',type=int,default=6)
    ap.add_argument('--out',type=Path,required=True)
    ap.set_defaults(config=seg.CONFIG,weights=seg.WEIGHTS,transformers_site=seg.SITE,device=torch.device('cuda'))
    run(ap.parse_args())
