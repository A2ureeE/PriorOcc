"""Recompute train-only teacher distributions without the 17-category lookup.

Preserve the Cityscapes posterior before argmax and a control with the
original discrete decisions. Pool the identical 8x8 pixels for both.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_local_segformer as src


def pixel_map(out_hw, original_wh):
    # Match the generator's OpenCV nearest upsample, then the student's
    # PIL nearest resize to 704 x 256, including their coordinate conventions.
    h,w = out_hw
    ids = np.arange(h*w,dtype=np.float32).reshape(h,w)
    up = cv2.resize(ids,original_wh,interpolation=cv2.INTER_NEAREST)
    grid = np.asarray(Image.fromarray(up).resize((704,256),Image.NEAREST))
    return torch.from_numpy(grid.astype(np.int64)).flatten()


def pool(raw, lookup):
    n,c = raw.shape[:2]
    dense = raw.float().flatten(2).index_select(2,lookup).view(n,c,256,704)
    soft = F.avg_pool2d(dense.softmax(1),8)
    hard = F.avg_pool2d(torch.zeros_like(dense).scatter_(1,dense.argmax(1,keepdim=True),1.),8)
    return soft.half().cpu(), (hard*64).byte().cpu()


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.report.exists():
        raise FileExistsError('Choose unused teacher outputs')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = src.source.build_index()
    train, dev = src.bench.scene_split([r['scene'] for r in records],5)
    if len(train)!=242 or set(train)&set(dev):
        raise ValueError('Expected six training scenes')
    model, processor, version = src.local_model(args)
    names = [model.config.id2label[i] for i in range(19)]
    if names[11:19] != ['person','rider','car','truck','bus','train','motorcycle','bicycle']:
        raise ValueError('Unexpected Cityscapes foreground IDs')
    soft,hard,tokens = [],[],[]
    maps = {}
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool_rgb:
        for j,i in enumerate(train):
            r = records[i]
            tokens.append(r['token'])
            images = list(pool_rgb.map(src.read_rgb,[(c['img_path'],None) for c in r['cams']]))
            if len(images)!=6 or len(set(im.size for im in images))!=1:
                raise ValueError('Six matching camera resolutions required')
            x = processor(images=images,return_tensors='pt')['pixel_values'].to(args.device)
            raw = model(pixel_values=x).logits
            key = (raw.shape[-2:],images[0].size)
            if key not in maps:
                maps[key] = pixel_map(*key).to(args.device)
            s,h = pool(raw,maps[key])
            if not torch.isfinite(s).all() or (h.sum(1)!=64).any():
                raise ValueError('Invalid teacher mass')
            soft.append(s)
            hard.append(h)
            if j%25==0:
                print('Frames',j+1,'elapsed',round(time.monotonic()-t,2),flush=True)
    elapsed = time.monotonic()-t
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    result = dict(train=train,tokens=tokens,names=names,soft=torch.stack(soft),hard=torch.stack(hard),
                  teacher_sha256=digest)
    with args.out.open('xb') as f:
        torch.save(result,f)
    report = dict(frames=len(train),names=names,shape=list(result['soft'].shape),processor=processor.size,
                  teacher_sha256=digest,cache_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                  torch=str(torch.__version__),transformers=version,device=torch.cuda.get_device_name(),
                  seconds=elapsed,bytes=args.out.stat().st_size,split='fold 5 train only',
                  timing='Six JPEGs to CPU 19-class soft and hard subcell targets. Excludes model load and final save.')
    with args.report.open('x') as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.set_defaults(config=src.CONFIG,weights=src.WEIGHTS,device=torch.device('cuda'),
                     transformers_site=src.SITE if src.SITE.is_dir() else None)
    cli.add_argument('--out',type=Path,default=Path('work_dirs/v106_teacher.pt'))
    cli.add_argument('--report',type=Path,default=Path('experiment_reports/v106_teacher_cache.json'))
    run(cli.parse_args())
