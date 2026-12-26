"""Pre-fit diagnostics for adjacent-ray ownership on training frames only.

LiDAR is the nearest return in each stride-16 cell. It need not come from
the exact ray and is already used for training. Treat it as an agreement
check, never independent validation or a unique foreground signal.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_pedestrian_teacher as ref, edge_transport as et
from tools.eval import city_supervision as cs

b = ref.b


def statistics(targets,dp,lidar):
    a,c,i,j,l,r,e,other = targets
    x,y = lidar.flatten()[a],lidar.flatten()[c]
    good = (x>=b.D_MIN)&(y>=b.D_MIN)&(x<b.D_MAX)&(y<b.D_MAX)
    near = ((x-(b.D_MIN+(i+.5)*b.D_STEP)).abs()<=1)&((y-(b.D_MIN+(j+.5)*b.D_STEP)).abs()<=1)
    order = ((x-y)*(i-j)>0)
    z = dp.permute(0,2,3,1).reshape(-1,dp.size(1))
    correct = et.margin(dp.float().clamp_min(1.e-20).log(),targets)>0
    kept = (z[a,i]>1/dp.size(1))&(z[c,j]>1/dp.size(1))
    u = torch.isin(l,torch.as_tensor(cs.DYNAMIC))
    v = torch.isin(r,torch.as_tensor(cs.DYNAMIC))
    groups = dict(all=l>=0,movable=u|v,background=~(u|v),pedestrian=(l==7)|(r==7),
                  car=(l==4)|(r==4))
    # All three modes retain the same per-frame total weight.
    values = torch.stack((torch.ones_like(e),good,good & near,good & order,correct,kept,e),1).double()
    for mode in et.MODES:
        w = et.weights(targets,mode).double()
        for name,take in groups.items():
            yield mode,name,(w[take]@values[take]).numpy()


@torch.inference_mode()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    p = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(p['scenes'],5)
    data,_ = cs.load(Path('work_dirs/v106_teacher.pt'),train,p['gt_paths'])
    nets = [ref.load(seed,'plain',p) for seed in (0,1)]
    total = defaultdict(lambda:np.zeros(7))
    for i in train:
        pts = b.make_frustum_ego(p['s2e'][i],p['K'][i],'cpu')
        with np.load(p['gt_paths'][i],allow_pickle=False) as gt:
            hits = b.surface.quadrant_hits(pts,torch.from_numpy(gt['semantics']),
                    torch.from_numpy(gt['mask_camera'].astype(bool)),b.GRID_CFG)
        targets = et.pairs(*hits,data[i][1])
        for seed,model in enumerate(nets):
            raw = model.depth_conv(p['feats'][i].float())
            dp = model.lifter.forward_marginal(raw[:,:b.D_BINS],raw[:,b.D_BINS:])[0]
            for mode,group,values in statistics(targets,dp,p['lidar_d'][i]):
                for scene in (p['scenes'][i],'all'):
                    total[seed,mode,group,scene] += values
    rows = []
    for (seed,mode,group,scene),(n,k,near,order,correct,kept,e) in sorted(total.items()):
        if n:
            rows.append(dict(seed=seed,mode=mode,group=group,scene=scene,pair_weight=n,lidar_weight=k,
                    lidar_near_pct=100*near/k if k else None,lidar_order_pct=100*order/k if k else None,
                    depth_assigned_pct=100*correct/n,both_above_cutoff_pct=100*kept/n,teacher_tv=e/n))
    with out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v110_edge_transport.csv'))
    run(cli.parse_args().out)
