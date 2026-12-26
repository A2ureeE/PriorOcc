"""What does an aligned 2D prior change in *this student's* 3D prediction?

Frozen v9.6, six training scenes only. v9.8_norm supplies the prior input
interface but all spatial parameters are from the RGB-only student. No extra
teacher trained. The effect on a pretrained model is not a distillation result.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import city_supervision as cs


def mapped(soft):
    q = cs.distribution(soft)
    p = q.new_zeros((len(q),17,*q.shape[-2:]))
    for j,i in cs.TABLE.items():
        if i!=255:
            p[:,i] += q[:,j]
    return p/p.sum(1,keepdim=True).clamp_min(1.e-8)


def counts(gt,before,after):
    base,cur = before.argmax(-1),after.argmax(-1)
    ok = cur==gt
    changed = cur!=base
    def hist(x,weight=None):
        return torch.bincount(x,weights=weight,minlength=18)
    n = hist(gt)
    tp = hist(gt[ok])
    def prob(logits):
        return logits.softmax(-1).gather(-1,gt[:,None]).flatten()
    delta = (prob(after)-prob(before)).double()
    return dict(n=n,tp=tp,union=n+hist(cur)-tp,corrected=hist(gt[changed & ok]),
                broken=hist(gt[changed & (gt==base)]),changed=hist(gt[changed]),
                delta_p=hist(gt,delta),gain=hist(gt,delta.clamp_min(0)),
                harm=hist(gt,(-delta).clamp_min(0)))


def miou(stats):
    return (stats['tp'][:17].double()/stats['union'][:17].clamp_min(1)).mean().item()*100


def outputs(totals):
    for (seed,scene,arm),r in sorted(totals.items()):
        for c in [*range(18),'occupied','all']:
            idx = slice(0,17) if c=='occupied' else slice(None) if c=='all' else c
            s = {name:q[idx].sum().item() for name,q in r.items()}
            if s['n']==0:
                continue
            score = miou(r) if c=='all' else None
            if c in ('all','occupied'):
                s['tp']=s['union']=None
            yield dict(seed=seed,scene=scene,arm=arm,category=c,miou17=score,**s)


@torch.inference_mode()
def run(out, threads):
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError(out)
    torch.set_num_threads(threads)
    start = time.monotonic()
    p = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,dev = b.scene_split(p['scenes'],5)
    if 'segs' in p or {p['scenes'][i] for i in train}&{p['scenes'][i] for i in dev}:
        raise ValueError('Expected training split from the RGB cache')
    teacher,sha = cs.load(Path('work_dirs/v106_teacher.pt'),train,p['gt_paths'])
    totals,checkpoints = {},{}
    for seed in (0,1):
        path = Path(f'work_dirs/v96_geometry/Real_v96_both_{seed}.pth')
        b.verify_fold(path,5)
        checkpoints[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = b.RealV7BenchModel('Real_v98_norm',p['depth_w'],p['depth_b']).eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        for j,i in enumerate(train):
            if j%20==0:
                print(seed,j,round(time.monotonic()-start,2),flush=True)
            feat = p['feats'][i]
            pts = b.make_frustum_ego(p['s2e'][i],p['K'][i],'cpu')
            prior = mapped(teacher[i][1])
            off = model(feat,pts,external=torch.zeros_like(prior))
            if j==0:
                ref = b.RealV7BenchModel('Real_v96_both',p['depth_w'],p['depth_b']).eval()
                ref.load_state_dict(model.state_dict())
                torch.testing.assert_close(off,ref(feat,pts),atol=0,rtol=0)
            with np.load(p['gt_paths'][i],allow_pickle=False) as d:
                mask = torch.from_numpy(d['mask_camera'].astype(bool))
                gt = torch.from_numpy(d['semantics'])[mask].long()
            base = off[0][mask]
            for arm,q in [('off',None),('correct_view',prior),('other_view',prior.roll(1,0))]:
                current = base if q is None else model(feat,pts,external=q)[0][mask]
                if not torch.isfinite(current).all():
                    raise ValueError('Nonfinite logits')
                stats = counts(gt,base,current)
                for scene in ('all',p['scenes'][i]):
                    key = seed,scene,arm
                    if key not in totals:
                        totals[key] = {k:v.clone() for k,v in stats.items()}
                    else:
                        for name,v in stats.items():
                            totals[key][name] += v
    rows = list(outputs(totals))
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(split='fold 5 train only',teacher_cache_sha256=sha,frames=len(train),
                torch=str(torch.__version__),device='cpu',threads=threads,checkpoints=checkpoints,
                seconds=time.monotonic()-start)
    with out.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v108_intervention.csv'))
    parser.add_argument('--threads',type=int,default=2)
    args = parser.parse_args()
    run(args.out,args.threads)
