"""Original supervision cells, including clipping and the sparse-depth selection.

Measure exact target class-depth mass before and after pruning. The quadrant
contains the target, but the projected point in the lifter is the cell center.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b

ray = b.ground_ray


def selected(dp,pts,grid):
    active = dp>1./dp.size(1)
    active.scatter_(1,dp.argmax(1,keepdim=True),True)
    valid = torch.ones_like(active)
    for j,axis in enumerate('xyz'):
        low,high,_ = grid[axis]
        valid &= (pts[...,j]>=low)&(pts[...,j]<high)
    return active&valid


def sample_index(hits,shape):
    d,c = hits
    sr,ix = (c>=0).nonzero(as_tuple=True)
    depth,label = d[sr,ix],c[sr,ix]
    n,bins,h,w = shape
    rows = ((ix//(h*w))*bins+depth)*(h*w)+ix%(h*w)
    return label,ix,rows


def measure(net,feat,pts,hits):
    raw = net.depth_conv(feat.float())
    dp,p,_,u,v = net.lifter.forward_marginal(raw[:,:b.D_BINS],raw[:,b.D_BINS:])
    label,pixel,rows = sample_index(hits,dp.shape)
    group = (label>=11)&(label<=14)
    sets = dict(all=torch.ones_like(group),ground=group,other=~group,
                pedestrian=label==7,dynamic=torch.isin(label,torch.tensor(b.city_supervision.DYNAMIC)))
    for mode in ray.MODES[:-1]:
        d,left,right = net.lifter.condition(pts,dp,p,u,v,mode)
        logq = net.lifter.live_log(left,right,pixel,rows)
        q = logq.gather(1,label[:,None])[:,0].exp()
        live = selected(d,pts,b.GRID_CFG)
        fraction = d.flatten()[rows]*q
        if mode=='group':
            initial = fraction
            kept = live.flatten()[rows]
        else:
            torch.testing.assert_close(fraction[~group],initial[~group],atol=5.e-8,rtol=2.e-5)
        active = live.flatten()[rows]
        values = torch.stack((torch.ones_like(fraction),active,(active & ~kept),(~active & kept),
                              fraction,fraction*active),1).double()
        for name,subset in sets.items():
            yield mode,name,np.r_[values[subset].sum(0).numpy(),live.sum().item(),1]


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(pack['scenes'],5)
    nets = {}
    for seed in (0,1):
        path = Path('work_dirs/v96_geometry')/f'Real_v96_both_{seed}.pth'
        b.verify_fold(path,5)
        net = b.RealV7BenchModel('Real_v115_group',pack['depth_w'],pack['depth_b']).eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        nets[seed] = net
    totals = defaultdict(lambda:np.zeros(8))
    for i in train:
        scene = pack['scenes'][i]
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
            y,m = torch.from_numpy(gt['semantics']),torch.from_numpy(gt['mask_camera'].astype(bool))
        hits = b.surface.quadrant_hits(pts,y,m,b.GRID_CFG)
        for seed,net in nets.items():
            for mode,name,vec in measure(net,pack['feats'][i],pts,hits):
                for scope in (scene,'all'):
                    totals[scope,seed,mode,name] += vec
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['scene','seed','mode','group','total','retained_pct','added','dropped',
                         'mean_joint','live_joint','live_per_frame'])
        for key,(n,act,add,drop,pre,post,t,frames) in sorted(totals.items()):
            if n:
                writer.writerow([*key,int(n),100.*act/n,int(add),int(drop),pre/n,post/n,t/frames])
    print(out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v115_planes.csv'))
    run(p.parse_args().out)
