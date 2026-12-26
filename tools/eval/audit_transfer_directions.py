"""Inspect actual v10.9 gradients at frozen train logits, before fitting.

A cell counts once in each applicable stratum. The foreground score derivative
is identical for every member class. Its sign is shown as an update to a logit,
not as a step on the network parameters. All runs use training frames only.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_pedestrian_teacher as ref
from tools.eval import city_supervision as cs, foreground_transfer as ft, foreground_order as order

b = ref.b


def measure(logits,q,s,surface_controls=False):
    x = logits.detach().requires_grad_(True)
    known = s.sum(1)>0
    fg = s[:,cs.DYNAMIC].sum(1)>0
    masks = dict(all=torch.ones_like(known),foreground=fg,pedestrian=s[:,7]>0,car=s[:,4]>0,
                 mixed=fg & (s[:,[i for i in range(17) if i not in cs.DYNAMIC]].sum(1)>0),
                 background=known & ~fg,unknown=~known)
    extra = order.MODES if surface_controls else ()
    for mode in ('binary',*ft.MODES,*extra):
        if mode in extra:
            loss = order.loss(x,s,mode)
        else:
            loss = cs.binary_loss(x,q) if mode=='binary' else ft.loss(x,q,s,mode)
        grad, = torch.autograd.grad(.25*loss,x)
        if not torch.isfinite(grad).all() or not torch.equal(grad[:,7],grad[:,4]):
            raise ValueError('Bad group gradient')
        step = -grad[:,7].double()*1.e6
        if mode in ('guard','both','shift',*extra) and (step[fg]<-1.e-5).any():
            raise ValueError('Protected cell under downward pressure')
        if mode in ('balance','both','shift',*extra):
            error = step.sum((1,2)).abs()
            if (error>1.e-5+step.abs().sum((1,2))*1.e-5).any():
                raise ValueError('Unbalanced view')
        for key,mask in masks.items():
            g = step[mask]
            yield mode,key,np.array([g.numel(),(g<0).sum().item(),(g>0).sum().item(),
                                     g.sum().item(),g.abs().sum().item()])


def run(out,surface_controls=False):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    p = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(p['scenes'],5)
    data,_ = cs.load(Path('work_dirs/v106_teacher.pt'),train,p['gt_paths'])
    totals = defaultdict(lambda:np.zeros(5))
    nets = [ref.load(seed,'plain',p) for seed in (0,1)]
    for i in train:
        q = cs.distribution(data[i][0])
        with np.load(p['gt_paths'][i],allow_pickle=False) as gt:
            pts = b.make_frustum_ego(p['s2e'][i],p['K'][i],'cpu')
            s,_ = b.surface.surface_targets(pts,torch.from_numpy(gt['semantics']),
                                           torch.from_numpy(gt['mask_camera'].astype(bool)),b.GRID_CFG)
        feat = b.frame_features(p,i,'cpu','Real_v106_plain').float()
        for seed,net in enumerate(nets):
            raw = net.lifter.s_vis(net.depth_conv(feat)[:,b.D_BINS:])
            for m,group,v in measure(raw,q,s,surface_controls):
                for scene in (p['scenes'][i],'all'):
                    totals[seed,m,scene,group] += v
    rows = []
    for (seed,m,scene,group),(n,down,up,g,ab) in sorted(totals.items()):
        if not n:
            continue
        base = totals[seed,'binary',scene,group][4]
        rows.append(dict(seed=seed,mode=m,scene=scene,group=group,cells=int(n),
                         down_pct=100*down/n,up_pct=100*up/n,signed_micro=g/n,
                         absolute_micro=ab/n,retained_abs_pct=100*ab/base if base else None))
    with out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v109_directions.csv'))
    parser.add_argument('--surface-controls',action='store_true')
    args = parser.parse_args()
    run(args.out,args.surface_controls)
