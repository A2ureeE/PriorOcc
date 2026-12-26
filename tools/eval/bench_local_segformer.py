"""Offline SegFormer-B2 six-camera latency and PNG agreement on train frames.

The local Cityscapes model is named 1024-1024, but the cached processor can
specify a different size. Time the unmodified processor and explicit sizes
separately. A point of comparison is the existing PNG, never an Occ3D label.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.generate_2d_seg_labels import CITYSCAPES_TO_NUSCENES
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval import eval_real_nuscenes_v7 as bench

HUB = (Path.home() / '.cache/huggingface/hub' /
       'models--nvidia--segformer-b2-finetuned-cityscapes-1024-1024/snapshots')
CONFIG = HUB / 'd633b2072669ca68d8f8e309de9b52bfdbf6bf72'
WEIGHTS = HUB / '0c7deb3b8c00f93d13c5e2d69763810e2114df0d/model.safetensors'
SITE = Path.home() / 'miniconda3/envs/test/lib/python3.9/site-packages'
CURRENT = np.array([CITYSCAPES_TO_NUSCENES[c] for c in range(19)], np.uint8)
LEGACY = CURRENT.copy()
LEGACY[[6, 7, 16]] = [8, 8, 9]  # Mapping before commit 7658b33.


def local_model(args):
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    # avnl supplies torch/vision, test supplies matching transformers and Hub.
    # This only changes the importing process, never the installed packages.
    if args.transformers_site:
        sys.path.insert(0, str(args.transformers_site))
    import transformers
    from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor
    cfg = SegformerConfig.from_json_file(str(args.config / 'config.json'))
    if cfg.depths != [3, 4, 6, 3] or cfg.num_labels != 19:
        raise ValueError('Expected SegFormer-B2 with 19 Cityscapes labels')
    processor = SegformerImageProcessor.from_pretrained(args.config, local_files_only=True)
    model = SegformerForSemanticSegmentation(cfg)
    model.load_state_dict(load_file(str(args.weights)), strict=True)
    return model.eval().to(args.device), processor, transformers.__version__


def samples(root, count, seed):
    """Draw without replacement, round-robin over the six training scenes."""
    def table(name):
        return json.loads((root / 'v1.0-mini' / (name + '.json')).read_text())
    names = {s['token']: s['name'] for s in table('scene')}
    ordered = sorted(table('sample'), key=lambda r: (names[r['scene_token']], r['timestamp']))
    scenes = [names[r['scene_token']] for r in ordered]
    train, _ = bench.scene_split(scenes, 5)
    if not 0 < count <= len(train):
        raise ValueError('Choose a positive frame count within the six training scenes')
    rng = np.random.default_rng(seed)
    groups = [list(rng.permutation([i for i in train if scenes[i] == scene]))
              for scene in sorted({scenes[i] for i in train})]
    chosen = []
    while len(chosen) < count:
        for group in groups:
            if group and len(chosen) < count:
                chosen.append(int(group.pop()))
    views = {ordered[i]['token']: {} for i in chosen}
    for item in table('sample_data'):
        token = item['sample_token']
        path = Path(item['filename'])
        if item['is_key_frame'] and token in views and path.parent.name in source.CAM_ORDER:
            views[token][path.parent.name] = path
    result = []
    for i in chosen:
        cams = views[ordered[i]['token']]
        files = [(root / cams[c], root / 'seg_2d_labels' / cams[c].with_suffix('.png'))
                 for c in source.CAM_ORDER]
        if not all(p.is_file() for pair in files for p in pair):
            raise FileNotFoundError(f'Missing RGB or reference PNG in frame {i}')
        result.append((i, scenes[i], files))
    return result


def read_rgb(pair):
    bgr = cv2.imread(str(pair[0]), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Undecodable RGB input')
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def agreement(preds, files):
    """Compare both mappings on exactly the same nearest-resized Cityscapes IDs."""
    counts = np.zeros(8, np.int64)
    for p, (_, path) in zip(preds, files):
        ref = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if ref is None or ref.shape != p.shape or ref.dtype != np.uint8:
            raise ValueError('Reference must be a matching single-channel uint8 PNG')
        valid = ref != 255
        if (ref[valid] > 16).any():
            raise ValueError('Unexpected PNG category')
        a, b = LEGACY[p] == ref, CURRENT[p] == ref
        counts += [ref.size, valid.sum(), a.sum(), b.sum(), (a & valid).sum(),
                   (b & valid).sum(), (ref == 8).sum(), (ref == 9).sum()]
    return counts


def rates(counts):
    n, v, a, b, av, bv, cone, trailer = map(int, counts)
    return dict(pixels=n, valid_png_pixels=v, png_cone_pixels=cone, png_trailer_pixels=trailer,
                old_equal_pixels=a, current_equal_pixels=b,
                old_agreement_pct=100 * a / n, current_agreement_pct=100 * b / n,
                old_valid_agreement_pct=100 * av / v if v else None,
                current_valid_agreement_pct=100 * bv / v if v else None)


def latency(values):
    return dict(median_ms=float(np.median(values)), p90_ms=float(np.percentile(values, 90)),
                mean_ms=float(np.mean(values)))


def measure(model, processor, frames, args, size, precision, batch):
    cuda = args.device.type == 'cuda'
    sync = torch.cuda.synchronize if cuda else lambda: None
    times, packet, checks = [], [], []
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    opts = {} if size == 'native' else dict(size=dict(height=int(size), width=int(size)))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j in range(-args.warmup, args.repeat * len(frames)):
            index, scene, files = frames[j % len(frames)]
            sync()
            start = time.perf_counter()
            images = list(pool.map(read_rgb, files))
            pixels = processor(images=images, return_tensors='pt', **opts)['pixel_values'].to(args.device)
            shape = list(pixels.shape)
            if shape[:2] != [6, 3]:
                raise ValueError('Expected a single six-view RGB frame')
            sync()
            begin = time.perf_counter()
            # Inputs are already device-resident. Time all six cameras even
            # when an OOM fallback has to use multiple model invocations.
            with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                raw = [model(pixel_values=x).logits for x in pixels.split(batch)]
            sync()
            end = time.perf_counter()
            labels = torch.cat([x.argmax(1).byte() for x in raw]).cpu().numpy()
            preds = [cv2.resize(p, im.size, interpolation=cv2.INTER_NEAREST) for p, im in zip(labels, images)]
            mapped = [CURRENT[p] for p in preds]
            finish = time.perf_counter()
            del raw, labels, pixels, mapped, images
            if j >= 0:
                times.append(1000 * (end - begin))
                packet.append(1000 * (finish - start))
                if j < len(frames):
                    checks.append((index, scene, agreement(preds, files)))
            del preds
    return dict(input_size=size, input_shape=shape, precision=precision, views_per_call=batch,
                calls_per_frame=6 // batch, measured_frames=len(times),
                forward=latency(times), rgb_to_labels=latency(packet),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
                agreement=rates(sum(row[2] for row in checks)),
                frame_agreement=[dict(index=i, scene=s, **rates(v)) for i, s, v in checks])


@torch.inference_mode()
def run(args):
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    if args.repeat < 1 or args.warmup < 0 or any(s != 'native' and int(s) < 32 for s in args.sizes):
        raise ValueError('Invalid repeats, warmup or image size')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.type == 'cuda':
        torch.cuda.set_device(args.device.index or 0)
        if 'bf16' in args.precision and not torch.cuda.is_bf16_supported():
            raise ValueError('BF16 unsupported')
    frames = samples(args.root, args.frames, args.seed)
    model, processor, version = local_model(args)
    results = []
    for size in args.sizes:
        for precision in args.precision:
            failed = []
            for batch in (6, 3, 2, 1):
                if batch > args.microbatch:
                    continue
                try:
                    row = measure(model, processor, frames, args, size, precision, batch)
                except torch.cuda.OutOfMemoryError:
                    if args.device.type != 'cuda' or batch == 1:
                        raise
                    failed.append(batch)
                    print('CUDA OOM, retrying smaller view batch', size, precision, batch, file=sys.stderr)
                else:
                    results.append(dict(oom_view_batches=failed, **row))
                    break
                gc.collect()
                torch.cuda.empty_cache()
    report = dict(model='nvidia/segformer-b2-finetuned-cityscapes-1024-1024',
                  parameters=sum(p.numel() for p in model.parameters()),
                  weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                  processor_size=processor.size, torch=str(torch.__version__), torchvision=torchvision.__version__,
                  transformers=version, device=str(args.device),
                  gpu=torch.cuda.get_device_name() if args.device.type == 'cuda' else None,
                  frames=args.frames, fold=5, split='train', seed=args.seed, warmup=args.warmup,
                  repeats=args.repeat, threads=args.threads, requested_views_per_call=args.microbatch,
                  timing='Per six-view frame. Forward excludes preprocessing, transfers and argmax. '
                         'RGB to labels includes OpenCV decode, processor, transfers, argmax, nearest '
                         'resize and lookup. No PNG I/O, overlap with next frame or occupancy network.',
                  png='Checked once per unique frame after timing. Agreement with pseudo-labels, not GT accuracy.',
                  results=results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=source.DATA_ROOT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--transformers-site', type=Path, default=SITE if SITE.is_dir() else None)
    parser.add_argument('--device', type=torch.device, default=torch.device('cpu'))
    parser.add_argument('--precision', nargs='+', choices=['fp32', 'bf16'], default=['fp32'])
    parser.add_argument('--sizes', nargs='+', default=['native', '1024'])
    parser.add_argument('--microbatch', type=int, choices=[1, 2, 3, 6], default=6)
    parser.add_argument('--frames', type=int, default=6)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=301)
    parser.add_argument('--out', type=Path, help='New report, or omit to print JSON only')
    run(parser.parse_args())
