"""Paired pedestrian transitions in the raw spatial endpoint on fold 5.

Swap *activations* on the identical frame, never weights or GT. A hybrid is a
diagnostic, not a deployable network or an identified causal mediation effect.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.audit_prior_ranges import range_id

PED,FREE = 7,17
ARMS = ('binary','binary_with_plain_prior','plain_with_binary_prior')


def hist(gt, a, b, distance):
    if any(x.shape!=gt.shape or x.ndim!=1 or x.dtype.kind not in 'iu'
           or (x<0).any() or (x>=n).any() for x,n in ((gt,18),(a,18),(b,18),(distance,3))):
        raise ValueError('Invalid paired categories or range')
    take = (gt==PED)|(a==PED)|(b==PED)
    code = ((distance[take].astype(np.int64)*18+gt[take])*18+a[take])*18+b[take]
    return np.bincount(code,minlength=3*18**3).reshape(3,18,18,18)


def summary(x):
    p = PED
    gt = x[p].sum()
    t0,t1 = x[p,p].sum(),x[p,:,p].sum()
    f0,f1 = x[:,p].sum()-t0,x[:,:,p].sum()-t1
    u0,u1 = max(1,gt+f0),max(1,gt+f1)
    lost,rec = t0-x[p,p,p],t1-x[p,p,p]
    fp_stable = x[:,p,p].sum()-x[p,p,p]
    def by_type(cm):
        return dict(tp=cm[p,p],miss_free=cm[p,FREE],miss_other=cm[p,:FREE].sum()-cm[p,p],
                    fp_free=cm[FREE,p],fp_other=cm[:FREE,p].sum()-cm[p,p])
    fn_pp = 50*(t1-t0)*(1/u0+1/u1)
    fp_pp = 50*(t0+t1)*(f0-f1)/(u0*u1)
    return dict(gt=gt,base_iou=100*t0/u0,iou=100*t1/u1,fn_pp=fn_pp,fp_pp=fp_pp,
                lost=lost,recovered=rec,fp_added=f1-fp_stable,fp_removed=f0-fp_stable,
                **{'base_'+k:v for k,v in by_type(x.sum(2)).items()},**by_type(x.sum(1)))


def write(path, rows):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def evaluate(model,feat,pts,mask,override=None):
    captured = []
    def prior(module,inputs,output):
        captured.append(output)
        return override
    handle = model.lifter.s_vis.register_forward_hook(prior)
    try:
        logits = model(feat,pts)
    finally:
        handle.remove()
    if len(captured)!=1 or not torch.isfinite(logits).all():
        raise ValueError('Expected one finite activation path')
    return logits[0][mask].argmax(-1).numpy(),captured[0]


@torch.inference_mode()
def run(out,threads):
    files = [out,out.with_name(out.stem+'_counts.csv'),out.with_suffix('.json')]
    if any(p.exists() for p in files):
        raise FileExistsError(out)
    torch.set_num_threads(threads)
    start = time.monotonic()
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,dev = b.scene_split(pack['scenes'],5)
    if len(dev)!=162 or 'segs' in pack or {pack['scenes'][j] for j in train}&{pack['scenes'][j] for j in dev}:
        raise ValueError('Expected held-out fold 5 RGB features')
    distance = range_id()
    total = defaultdict(lambda:np.zeros((3,18,18,18),np.int64))
    digests = {}
    for seed in (0,1):
        models = []
        for mode in ('plain','binary'):
            name = 'Real_v106_'+mode
            path = Path('work_dirs/v106_geometry')/f'{name}_{seed}.pth'
            b.verify_fold(path,5)
            digests[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
            model = b.RealV7BenchModel(name,pack['depth_w'],pack['depth_b']).eval()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models.append(model)
        for j,i in enumerate(dev):
            if j%20==0:
                print(seed,j,round(time.monotonic()-start,2),flush=True)
            feat = b.frame_features(pack,i,'cpu',models[0].variant)
            pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
            with np.load(pack['gt_paths'][i],allow_pickle=False) as file:
                valid = file['mask_camera'].astype(bool)
                gt = file['semantics'][valid]
            dist = distance[valid.ravel()]
            mask = torch.from_numpy(valid)
            a,pa = evaluate(models[0],feat,pts,mask)
            c,pc = evaluate(models[1],feat,pts,mask)
            bc,_ = evaluate(models[1],feat,pts,mask,pa)
            ac,_ = evaluate(models[0],feat,pts,mask,pc)
            for arm,current in zip(ARMS,(c,bc,ac)):
                m = hist(gt,a,current,dist)
                for scene in ('all',pack['scenes'][i]):
                    total[seed,scene,arm] += m
        print(seed,summary(total[seed,'all','binary'].sum(0)),flush=True)
    result,counts = [],[]
    for (seed,scene,arm),m in sorted(total.items()):
        for tag,x in zip(('all','0-20','20-40','40+'),[m.sum(0),*m]):
            key = dict(seed=seed,scene=scene,arm=arm,distance=tag)
            result.append(dict(**key,**summary(x)))
            if scene!='all' and tag!='all':
                for y,a,p in zip(*np.nonzero(x)):
                    counts.append(dict(**key,gt=y,plain=a,pred=p,count=x[y,a,p]))
    curves = list(csv.DictReader(Path('experiment_reports/v106_curve.csv').open()))
    reference = {(r['model'][10:],int(r['seed'])):float(r['ped']) for r in curves
                 if int(r['epoch'])==6 and r['model'] in ('Real_v106_plain','Real_v106_binary')}
    deltas = {}
    for r in result:
        if r['scene']==r['distance']=='all' and r['arm']=='binary':
            for arm,k in (('plain','base_iou'),('binary','iou')):
                deltas[f"{arm}_{r['seed']}"] = r[k]-reference[arm,r['seed']]
    write(files[0],result)
    write(files[1],counts)
    meta = dict(endpoint='raw single-frame, camera-visible',device='cpu',threads=threads,
                torch=str(torch.__version__),seconds=time.monotonic()-start,
                checkpoints=digests,cpu_minus_gpu_ped_pp=deltas)
    with files[2].open('x') as f:
        json.dump(meta,f,indent=2)
    print(deltas)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v106_pedestrian_crossover.csv'))
    parser.add_argument('--threads',type=int,default=2)
    args = parser.parse_args()
    run(args.out,args.threads)
