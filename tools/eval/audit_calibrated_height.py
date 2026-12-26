"""Can ray height predict residual depth errors after a fixed RGB student?

Fit one regularized Newton step on five training scenes, score on the sixth.
All six were seen by the original RGB student. No development scenes. Each
labelled ray has unit weight in fitting; reporting counts valid subrays, or
nearest lidar returns in a separate check. No future/3D IoU is inferred.
"""
import argparse
import csv
import importlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.forecast_priorocc_mini import DYNAMIC

cal = importlib.import_module('_v7_real.priorocc_calibrated')
VARIANT = 'Real_v96_both'
MODES = ('shared','range','height')


def flatten(x):
    return x.permute(0,2,3,1).reshape(-1,x.size(1))


def fit_terms(dp, features, q, d, c):
    """Gradient of target log probability and its negative Hessian at zero."""
    rays = (c>=0).any(0)
    y = torch.zeros_like(dp).scatter_add_(1,d.T,(c.T>=0).to(dp.dtype))
    y = y / y.sum(1,keepdim=True).clamp_min(1.)
    error = ((y-dp)*rays[:,None])[...,None]
    score = q.T @ (features*error).sum(1)
    centered = features-(features*dp[...,None]).sum(1,keepdim=True)
    cov = torch.bmm(centered.transpose(1,2),centered*(dp*rays[:,None])[...,None])
    product = (q[:,:,None]*q[:,None,:]).flatten(1)
    info = (product.T @ cov.flatten(1)).reshape(q.size(1),q.size(1),4,4)
    info = info.permute(0,2,1,3).reshape(score.numel(),score.numel())
    return score.double(), info.double(), rays.sum()


def fit(terms):
    gradient, info, total = (sum(t) for t in zip(*terms))
    return torch.linalg.solve(info + 1.e-3*total*torch.eye(info.size(0),dtype=info.dtype),
                              gradient.flatten()).view_as(gradient).float()


def evidence(mode, pts, q):
    basis = cal.coordinates(pts, mode=='range')
    basis = basis.permute(0,2,3,1,4).reshape(-1,pts.size(1),4)
    return basis, torch.full_like(q,1./q.size(1)) if mode=='shared' else q


def outcomes(dp, k, ray, d):
    """Include fixed-budget and the actual original threshold, before clipping."""
    live = dp > 1./dp.size(1)
    live.scatter_(1,dp.argmax(1,keepdim=True),True)
    prob = dp[ray,d]
    pred = dp.argmax(1)[ray]
    # Stable ties prefer the smaller depth index in all arms.
    order = dp.argsort(dim=1,descending=True,stable=True)
    rank = order.argsort(1)[ray,d]
    return torch.stack((-prob.clamp_min(1e-30).log(), ((pred-d).abs()<=2).float(),
                        live[ray,d], rank<k[ray], live.sum(1)[ray].float()),1).double()


def groups(dd, cls, lidar):
    sub, ray = (cls>=0).nonzero(as_tuple=True)
    d, c = dd[sub,ray], cls[sub,ray]
    yield 'surface',ray,d
    masks = dict(dynamic=torch.isin(c,torch.tensor(DYNAMIC)),pedestrian=c==7,
                 road=c==11,far=d>=38)
    for name,m in masks.items():
        yield name,ray[m],d[m]
    valid = ((lidar>=b.D_MIN)&(lidar<b.D_MAX)).nonzero().flatten()
    yield 'lidar',valid,((lidar[valid]-b.D_MIN)/b.D_STEP).long()


def score(frame, pts, scene, params, totals):
    dp,q,d,c,lidar = frame
    k = (dp > 1./dp.size(1)).sum(1).clamp_min(1)
    obs = list(groups(d,c,lidar))
    rays, depths = (torch.cat(v) for v in zip(*(x[1:] for x in obs)))
    for mode in ('base',*MODES,'wrong_row'):
        if mode=='base':
            prob = dp
        else:
            ref = 'height' if mode=='wrong_row' else mode
            features, prior = evidence(ref,pts.roll(pts.size(2)//2,2) if mode=='wrong_row' else pts,q)
            tilt = (features*(prior@params[ref])[:,None,:]).sum(-1)
            prob = (dp.clamp_min(1e-30).log()+tilt).softmax(1)
        result = outcomes(prob,k,rays,depths)
        start = 0
        for name,r,_ in obs:
            row = np.r_[len(r),result[start:start+len(r)].sum(0).numpy()]
            for scope in (scene,'all'):
                totals[scope,mode,name] += row
            start += len(r)


def extract(net, pack, i, pts):
    raw = net.depth_conv(pack['feats'][i].float())
    dp,prior,*_ = net.lifter.forward_marginal(raw[:,:b.D_BINS],raw[:,b.D_BINS:])
    if Path(pack['gt_paths'][i]).parent.parent.name!=pack['scenes'][i]:
        raise ValueError('Mismatched frame')
    with np.load(pack['gt_paths'][i]) as f:
        gt = torch.from_numpy(f['semantics'])
        mask = torch.from_numpy(f['mask_camera'].astype(bool))
    dd, cls = b.surface.quadrant_hits(pts,gt,mask,b.GRID_CFG)
    return flatten(dp),flatten(prior).softmax(1),dd,cls,pack['lidar_d'][i].flatten()


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    pack = b.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    ids, _ = b.scene_split(pack['scenes'],5)
    scenes = sorted({pack['scenes'][i] for i in ids})
    if len(scenes)!=6 or len(ids)!=242:
        raise ValueError('Expected six training scenes')
    def points(i):
        return b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')

    rows = []
    for seed in (0,1):
        path = Path('work_dirs/v96_geometry')/f'{VARIANT}_{seed}.pth'
        b.verify_fold(path,5)
        net = b.RealV7BenchModel(VARIANT,pack['depth_w'],pack['depth_b']).eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        terms = defaultdict(list)
        cache = {}
        for i in ids:
            pts = points(i)
            dp,q,d,c,lid = extract(net,pack,i,pts)
            cache[i] = dp,q,d,c,lid
            for mode in MODES:
                terms[pack['scenes'][i],mode].append(
                    fit_terms(dp,*evidence(mode,pts,q),d,c))
        print('Scenes fit for',seed,flush=True)
        totals = defaultdict(lambda:np.zeros(6))
        for scene in scenes:
            tables = {m:fit([x for s in scenes if s!=scene for x in terms[s,m]]) for m in MODES}
            for i in ids:
                if pack['scenes'][i]==scene:
                    score(cache.pop(i),points(i),scene,tables,totals)
        for key,vals in sorted(totals.items()):
            if vals[0]:
                values = vals[1:]/vals[0]
                values[1:4] *= 100
                rows.append((seed,*key,int(vals[0]),*values))
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(('seed','scene','mode','group','n','nll','within_1m_pct',
                         'retained_pct','same_k_pct','mean_bins'))
        writer.writerows(rows)
    print(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v111_height.csv'))
    run(parser.parse_args().out)
