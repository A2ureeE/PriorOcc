"""Diagnose direct teacher supervision on both final no-teacher v9.0 models.

The dot product uses gradients at the 17 camera logits of the SAME cell.
It is a local, first-order diagnostic, not a gradient on model parameters.
No changes to any weights, selection rules or labels.
"""
import argparse
import csv
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.audit_camera_transfer import maps


def analyze(p, s, q):
    if p.shape != s.shape or p.shape != q.shape or p.ndim != 4 or p.size(1)!=17:
        raise ValueError('Expected matching camera predictions and targets')
    valid = (s.sum(1) > .01) & (q.sum(1) > .01)
    known = (s>0).sum(1)
    unsupported = s.gather(1,q.argmax(1,keepdim=True)).squeeze(1)==0
    overlap = ((s>0)*q).sum(1)
    gs, gt = p-s, p-q
    conflict = (gs*gt).sum(1)<0.
    # The two mean CEs have different denominators. Scale the extra
    # derivative to the existing CE before asking if the total reverses it.
    scale = (s.sum(1)>.01).sum()/(q.sum(1)>.01).sum().clamp_min(1)
    reversed_step = (gs*(gs+scale*gt)).sum(1)<0.
    groups = dict(all=valid, single=known==1, mixed=known>1,
                  supported=~unsupported, unsupported=unsupported,
                  disjoint=overlap==0)
    names = ('bicycle','car','motorcycle','pedestrian','truck','road')
    parts = [(key, valid & mask, None) for key, mask in groups.items()]
    parts += [(name, valid & (s[:,c]>0), c) for c,name in zip((2,4,6,7,10,11),names)]
    for key, keep, cls in parts:
        values = [keep.sum(),(keep & unsupported).sum(), (keep & conflict).sum(),
                  (keep & reversed_step).sum()]
        if cls is not None:
            # A positive CE gradient on the category logit pushes it down.
            opposes = (s[:,cls]>p[:,cls]) & (q[:,cls]<p[:,cls])
            values.extend([(keep & (q[:,cls]==0)).sum(),(keep & opposes).sum(),
                           (keep & (q.argmax(1)==cls)).sum()])
        yield key, torch.stack(values).long()


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack, tr, va, gt, mask = b.load_mini(Path('work_dirs/mini_aligned.pt'),5)
    if len(tr)!=242 or set(tr)&set(va):
        raise ValueError('Wrong training split')
    models = []
    for seed in (0,1):
        path = Path(f'work_dirs/v103_geometry/Real_v90_early_{seed}.pth')
        b.verify_fold(path,5)
        model = b.RealV7BenchModel('Real_v90_early',pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models.append(model.eval())
    totals = {}
    for i in tr:
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        s,_ = b.surface.surface_targets(pts,gt[i],mask[i],b.GRID_CFG)
        q = b.pv7.mapped_cityscapes(pack['segs'][i])
        for seed,model in enumerate(models):
            p = maps(model,pack['feats'][i].float())['context']
            for key, v in analyze(p,s,q):
                for scene in ('all',pack['scenes'][i]):
                    k = (seed,scene,key)
                    totals[k] = totals.get(k,0)+v
    with out.open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','scene','subset','cells','unsupported_top','opposed','reversed_combined',
                    'absent_class','opposed_class','top_class'])
        for k,values in totals.items():
            w.writerow([*k,*values.tolist(),*(['']*(7-len(values)))])
    print('Done',len(totals))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args().out)
