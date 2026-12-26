"""Frozen pre-pruning probe on fold-5 train only, using corrected targets.

Report top-bin precision, NLL, hit coverage at the operating threshold and
hit coverage with the original per-cell count. Do not infer occupancy IoU.
"""
import argparse
from collections import defaultdict
import csv
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_calibrated_height as h, physical_surface

b = h.b
ray = importlib.import_module('_v7_real.priorocc_ground_ray')


def predictions(net,feat,points):
    raw = net.depth_conv(feat.float())
    dp,p,_,u,v = net.lifter.forward_marginal(raw[:,:b.D_BINS],raw[:,b.D_BINS:])
    hit = ray.likelihood(points)
    r = ray.ratio(dp,hit)
    shifted = ray.ratio(dp,hit.roll(hit.size(2)//2,2))
    yield 'original',dp
    yield 'all',dp*r
    yield 'aligned',ray.distribute(dp,p,r)
    yield 'wrong_row',ray.distribute(dp,p,shifted)
    yield 'wrong_view',ray.distribute(dp,p.roll(1,0),r)
    score = ray.group_score(p,u,v,net.lifter.j_scale,dp.size(1))
    yield 'protected',ray.transport(dp,score,hit)[0]
    yield 'protected_wrong',ray.transport(dp,score,hit.roll(hit.size(2)//2,2))[0]


def record(totals,seed,scene,rows,hits,lidar):
    groups = list(h.groups(*hits,lidar))
    rays,depths = (torch.cat(items) for items in zip(*(g[1:] for g in groups)))
    k = None
    for name,prob in rows:
        if not torch.isfinite(prob).all() or (prob.sum(1)-1).abs().max()>1.e-5:
            raise ValueError('Depth mass changed')
        dp = h.flatten(prob)
        if k is None:
            if name!='original':
                raise ValueError('Expected control as first result')
            k = (dp > 1./dp.size(1)).sum(1).clamp_min(1)
        summary = h.outcomes(dp,k,rays,depths)
        first = 0
        for key,ids,_ in groups:
            n = len(ids)
            if n:
                row = np.r_[n,summary[first:first+n].sum(0).numpy()]
                for scope in (scene,'all'):
                    totals[seed,scope,name,key] += row
            first += n


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    pack = b.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    train,_ = b.scene_split(pack['scenes'],5)
    nets = []
    for seed in (0,1):
        path = Path('work_dirs/v96_geometry')/f'{h.VARIANT}_{seed}.pth'
        b.verify_fold(path,5)
        net = b.RealV7BenchModel(h.VARIANT,pack['depth_w'],pack['depth_b']).eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        nets.append(net)
    totals = defaultdict(lambda:np.zeros(6))
    for i in train:
        with np.load(pack['gt_paths'][i]) as gt:
            labels = torch.from_numpy(gt['semantics'])
            visible = torch.from_numpy(gt['mask_camera'].astype(bool))
        y,m = physical_surface.proxy(labels,visible)
        points = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        hits = b.surface.quadrant_hits(points,y,m,b.GRID_CFG)
        for seed,net in enumerate(nets):
            record(totals,seed,pack['scenes'][i],predictions(net,pack['feats'][i],points),
                   hits,pack['lidar_d'][i].flatten())
    with out.open('x',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('seed','scene','mode','group','n','nll','within_1m_pct',
                         'retained_pct','same_k_pct','mean_bins'))
        for key,values in sorted(totals.items()):
            average = values[1:]/values[0]
            average[1:4] *= 100
            writer.writerow([*key,int(values[0]),*average])
    print(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v115_ray.csv'))
    run(parser.parse_args().out)
