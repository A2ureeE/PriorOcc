"""Measure the remaining alignment of class evidence after the shared decoder.

Fit only on five fold-5 training scenes, test on the sixth, rotate. The
spatial model itself has seen the six scenes. These are local derivatives,
never a claim about hard occupancy decisions or independent generalization.
"""
import argparse
import csv
import importlib
from pathlib import Path
import sys

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
cs = importlib.import_module('_v7_real.priorocc_column_semantics')


def terms(q,p,y):
    """Exact score and curvature for NLL of a column-wise conditional softmax."""
    mean = (p[:,None]*q).sum(-1)
    actual = q.gather(2,y[:,None,None].expand(-1,q.size(1),1)).squeeze(-1)
    g = (actual-mean).sum(0,dtype=torch.float64)
    v = q-mean[:,:,None]
    h = ((v*p[:,None]).transpose(0,1).reshape(q.size(1),-1) @
         v.transpose(0,1).reshape(q.size(1),-1).T).double()
    return g,h


def fit(g,h,mode):
    # Normalize the Hessian regularizer by the average observed curvature.
    if mode=='shallow':
        g,h = g.sum(0,keepdim=True),h.sum(0,keepdim=True)
    trace = h.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)
    ridge = (trace*.01+1.e-6)[...,None]*torch.eye(3,dtype=h.dtype)
    w = torch.linalg.solve(h+ridge,g[...,None]).squeeze(-1)
    return w.expand(16,3)


def evaluate(stats):
    for name,(n,g,h) in stats.items():
        for scene in range(n.size(0)):
            other = [i for i in range(len(n)) if i!=scene]
            weights = fit(g[other].sum(0),h[other].sum(0),name)
            step = (weights*g[scene]).sum()
            quad = (weights.unsqueeze(-2)@h[scene]@weights.unsqueeze(-1)).sum()
            yield name,scene,int(n[scene]),float(step),float(.5*quad),weights


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(pack['scenes'],5)
    scenes = sorted({pack['scenes'][i] for i in train})
    assert len(scenes)==6
    rows = []
    for seed in (0,1):
        path = Path('work_dirs/v109_geometry')/f'Real_v109_both_{seed}.pth'
        b.verify_fold(path,5)
        net = b.RealV7BenchModel('Real_v109_both',pack['depth_w'],pack['depth_b'])
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        net.eval()
        def zeros(*s):
            return torch.zeros((6,*s),dtype=torch.float64)
        stats = {name:(zeros(),zeros(16,3),zeros(16,3,3)) for name in cs.MODES}
        compact = []
        handle = net.net.register_forward_pre_hook(lambda module,inputs:compact.append(inputs[1]))
        for i in train:
            scene = scenes.index(pack['scenes'][i])
            with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
                y = torch.from_numpy(gt['semantics'])
                mask = torch.from_numpy(gt['mask_camera'].astype(bool))&(y<17)
            pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
            logits = net(pack['feats'][i],pts)[0]
            base = cs.evidence(compact.pop())[0].transpose(0,1)
            for z in range(16):
                valid = mask[:,:,z]
                if not valid.any():
                    continue
                q = base[valid]
                p = logits[:,:,z,:17][valid].exp()
                labels = y[:,:,z][valid].long()
                for name,(n,g,h) in stats.items():
                    gx,hx = terms(cs.features(q,name),p,labels)
                    g[scene,z]+=gx
                    h[scene,z]+=hx
                    n[scene]+=len(labels)
        handle.remove()
        for name,scene,n,step,cost,w in evaluate(stats):
            rows.append([seed,name,scenes[scene],n,step/n,cost/n,(step-cost)/n,*w.flatten().tolist()])
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','mode','scene','occupied','slope','cost','quadratic_improvement',
                        *(f'z{i}_r{r}' for i in range(16) for r in range(3))])
        writer.writerows(rows)
    print(out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v125_score.csv'))
    run(p.parse_args().out)
