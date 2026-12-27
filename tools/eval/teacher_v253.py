"""Offline teacher targets sampled at the same rays as the bottom-crop front end.

The historical teacher used a whole-image stretch. That cache is retained
only for verification and a deliberate misregistration control. It is not a
valid 1:1 pixel grid for the current external backbone.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import cv2
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import prepare_city_teacher as original, targets_v221 as data
from tools.eval import city_supervision as city

src = original.src
require,digest = data.require,data.digest
ROOT = Path('work_dirs/v253')
RECORD = Path('experiment_reports/v253_teacher.json')
ORIGINAL = Path('experiment_reports/v106_teacher_cache.json')


def sample(logits,grid):
    """Read a distribution in original camera coordinates. No label mapping."""
    if logits.ndim!=4 or logits.shape[:2]!=(6,19):
        raise ValueError('Six full-image teacher predictions required')
    if grid=='endpoint':
        y,x = torch.meshgrid(torch.linspace(0.,255.,16,device=logits.device),
                             torch.linspace(0.,703.,44,device=logits.device),indexing='ij')
        # Raw camera coordinates of space_v211.frustum. PyTorch uses pixel
        # centers when grid_sample receives align_corners=False.
        u = (x/.44+.5)/1600.
        v = ((y+140.)/.44+.5)/900.
    elif grid=='center':
        y,x = torch.meshgrid(torch.arange(16,device=logits.device),
                             torch.arange(44,device=logits.device),indexing='ij')
        u = (16*x+8.)/704.
        v = (16*y+8.+140.)/396.
    elif grid=='stretch':
        y,x = torch.meshgrid(torch.arange(16,device=logits.device),
                             torch.arange(44,device=logits.device),indexing='ij')
        u = (16*x+8.)/704.
        v = (16*y+8.)/256.
    else:
        raise ValueError('Unknown grid')
    uv = torch.stack([u,v],-1)[None].expand(6,-1,-1,-1)
    out = F.grid_sample(logits.float().softmax(1),uv*2.-1.,padding_mode='border',align_corners=False)
    return out.permute(0,2,3,1).reshape(-1,19).contiguous()


def load(mode='endpoint',work=ROOT,record=RECORD):
    rec = json.loads(record.read_text())
    path = work/(mode+'.pt')
    require(rec['program']==digest(Path(__file__)) and rec['frames']==242 and rec['training_only'] and
            rec['outputs'][mode]==digest(path) and rec['archive']==digest(data.t.cache.REPORT),
            'Unverified teacher alignment')
    q = torch.load(path,map_location='cpu',weights_only=True).float()
    require(q.shape==(242,4224,19) and q.min()>=0 and (q.sum(2)-1.).abs().max()<.001,'Invalid probabilities')
    return q/q.sum(-1,keepdim=True)


@torch.inference_mode()
def run(args):
    require(not args.work.exists() and not args.report.exists(),'Need new teacher output')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train,pack = data.open_train()
    records = src.source.build_index()
    old = json.loads(ORIGINAL.read_text())
    cache,sha = city.load(Path('work_dirs/v106_teacher.pt'),train.ids,pack['gt_paths'])
    require(tuple(src.source.CAM_ORDER)==tuple(data.t.table.windows.CAMERAS),'Camera order changed')
    require(digest(args.weights)==old['teacher_sha256'],'Teacher weights changed')
    model,processor,version = src.local_model(args)
    names = [model.config.id2label[i] for i in range(19)]
    require(names==old['names'] and processor.size==old['processor'],'Teacher labels or processor changed')
    values = {mode:[] for mode in ('endpoint','center','stretch')}
    checks = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j,idx in enumerate(train.ids):
            record = records[idx]
            require(record['token']==train.geometry['tokens'][j] and
                    tuple(cam['name'] for cam in record['cams'])==src.source.CAM_ORDER,'Camera identity changed')
            images = list(pool.map(src.read_rgb,[(cam['img_path'],None) for cam in record['cams']]))
            require(all(im.size==(1600,900) for im in images),'Unexpected sensor area')
            x = processor(images=images,return_tensors='pt')['pixel_values'].cuda()
            logits = model(pixel_values=x).logits
            if j in (0,23,96,135,177,241):
                original_map = original.pixel_map(logits.shape[-2:],(1600,900)).to(logits.device)
                soft,hard = original.pool(logits,original_map)
                true_h,true_s = cache[idx]
                difference = float((soft.float()-true_s.float()).abs().mean())
                mismatch = float((hard!=true_h).float().mean())
                require(difference<1.e-5 and mismatch<.001,'Teacher did not reproduce its old grid')
                checks.append(dict(index=j,soft=difference,hard=mismatch))
            for mode in values:
                values[mode].append(sample(logits,mode).half().cpu())
            if j%40==0:
                print('train',j,round(time.monotonic()-start,1),flush=True)
    args.work.mkdir(parents=True)
    outputs = {}
    for mode,parts in values.items():
        file = args.work/(mode+'.pt')
        torch.save(torch.stack(parts),file)
        outputs[mode] = digest(file)
    result = dict(program=digest(Path(__file__)),teacher=old['teacher_sha256'],old_cache=sha,
                  archive=digest(data.t.cache.REPORT),training_only=True,frames=len(train.ids),
                  labels=names,grid='bottom crop 704x396 at offset y=140, endpoint samples',
                  cameras=src.source.CAM_ORDER,outputs=outputs,replays=checks,transformers=version,
                  seconds=time.monotonic()-start)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for mode in values:
        load(mode,args.work,args.report)


if __name__=='__main__':
    p = ArgumentParser()
    p.set_defaults(config=src.CONFIG,weights=src.WEIGHTS,device=torch.device('cuda'),
                   transformers_site=src.SITE if src.SITE.is_dir() else None)
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--report',type=Path,default=RECORD)
    run(p.parse_args())
