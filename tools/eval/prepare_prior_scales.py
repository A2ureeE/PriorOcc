"""Capture two already-computed R50 maps and train-only subcell pseudo labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import check_priorocc_v7_images as images
b = images.bench


def view(cam,teacher):
    with Image.open(cam['img_path']) as im:
        pixels = np.array(im.convert('RGB').resize((704,256),Image.BILINEAR))
    if not teacher:
        return pixels,None
    with Image.open(cam['seg_path']) as im:
        labels = np.array(im.resize((704,256),Image.NEAREST))
    return pixels,counts(labels)


def counts(labels):
    if labels.shape!=(256,704) or ((labels>=17)&(labels!=255)).any():
        raise ValueError('Need mapped camera labels')
    a = labels.reshape(32,8,88,8).transpose(0,2,1,3).reshape(-1,64)
    a = np.minimum(a,17) + 18*np.arange(len(a),dtype=np.int32)[:,None]
    return np.bincount(a.ravel(),minlength=32*88*18).reshape(32,88,18)[:,:,:17].transpose(2,0,1).astype(np.uint8)


def verify_counts(c,q):
    # Preserve the same order of pooling, normalization and FP16 rounding.
    x = c.float().reshape(6,17,16,2,44,2).sum((3,5))
    total = x.sum(1,keepdim=True)
    p = torch.where(total>2,x/total.clamp_min(1.),0.).half()
    torch.testing.assert_close(p,q.half(),rtol=0,atol=0)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.root
    metadata = root/'v101_inputs.json'
    deploy = root/'v101_rgb.json'
    raw = root/'v101_scales.bin'
    teacher = root/'v101_labels.pt'
    if any(x.exists() for x in [raw,teacher,args.report,metadata,deploy]):
        raise FileExistsError('Use fresh paths for feature extraction')
    cache = root/'mini_aligned.pt'
    pack = b.input_cache(cache,mmap=True)
    train,dev = b.scene_split(pack['scenes'],5)
    records = images.source.build_index()
    if [row['gt_path'] for row in records]!=pack['gt_paths'] or len(train)!=242 or len(dev)!=162:
        raise ValueError('Expected aligned frame identities on mini split 5')
    model = images.source.FrozenFlashOccBackbone(args.backbone).cuda().eval()
    audit = hashlib.sha256()
    error = []
    targets = {}
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool, raw.open('xb') as f:
        for i,rec in enumerate(records):
            ims,labels = zip(*pool.map(view,rec['cams'],[i in train]*6))
            rgb = images.normalized(torch.from_numpy(np.stack(ims)),'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                feat,fine,coarse = model(rgb,return_scales=True)
                if i in (train[0],dev[0]):
                    old = model(rgb)
                    torch.testing.assert_close(old,feat,rtol=0,atol=0)
            ref = pack['feats'][i].cuda().float()
            delta = float((feat.float()-ref).norm()/ref.norm().clamp_min(1.e-8))
            if not 0.<=delta<.02:
                raise ValueError(f'Cached top features differ at {i}: {delta}')
            error.append(delta)
            if fine.shape!=(6,256,32,88) or coarse.shape!=(6,512,16,44):
                raise ValueError('Unexpected R50 tap shape')
            for tap in (fine,coarse):
                if tap.dtype!=torch.bfloat16 or not torch.isfinite(tap).all():
                    raise ValueError('Expected finite BF16 activations')
                values = memoryview(tap.contiguous().cpu().view(torch.int16).numpy()).cast('B')
                audit.update(values)
                f.write(values)
            if i in train:
                c = torch.from_numpy(np.stack(labels))
                verify_counts(c,pack['segs'][i])
                targets[i] = c
            if (i+1)%50==0:
                print('captured',i+1,'frames',round(time.perf_counter()-start,1),flush=True)
    if set(targets)!=set(train):
        raise ValueError('Missing train frame or leaked development PNG')
    torch.save(targets,teacher)
    info = dict(frames=len(records),tokens=[Path(p).parent.name for p in pack['gt_paths']],
                scales=raw.name,scale_bytes=raw.stat().st_size,scale_sha256=audit.hexdigest(),
                backbone_sha256=hashlib.sha256(args.backbone.read_bytes()).hexdigest(),
                cache='v86_rgb.pt')
    with deploy.open('x') as f:
        json.dump(info,f)
    info.update(teacher=teacher.name,train=train,teacher_sha256=hashlib.sha256(teacher.read_bytes()).hexdigest())
    with metadata.open('x') as f:
        json.dump(info,f)
    summary = dict(frames=len(records),teacher_frames=len(train),teacher_views=len(train)*6,
                   teacher_bytes=teacher.stat().st_size,elapsed_s=time.perf_counter()-start,
                   aggregated_exact=True,raw_sha256=audit.hexdigest(),max_relative_l2=max(error),
                   original_tapped_exact_frames=[train[0],dev[0]],backbone_sha256=info['backbone_sha256'],
                   teacher_sha256=info['teacher_sha256'],raw_bytes=raw.stat().st_size,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20,gpu=torch.cuda.get_device_name())
    print(summary,flush=True)
    with args.report.open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('work_dirs'))
    p.add_argument('--backbone',type=Path,default=images.source.CKPT_PATH)
    p.add_argument('--report',type=Path,default=Path('experiment_reports/v101_extraction.json'))
    run(p.parse_args())
