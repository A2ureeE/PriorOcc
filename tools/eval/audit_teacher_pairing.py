"""Conditional assignment probe on the six training scenes only.

One observation = two visible first hits with different classes in one
stride-16 cell. The unordered candidate class pair is GIVEN. Each model
predicts its assignment to the two quadrants. The depth task also gives
each quadrant's first-hit depth and excludes equal-depth pairs. It tests
class assignment conditional on this linkage, not depth estimation.

Leave one train scene out. In the other five, fit a zero-intercept ridge
score per unordered class pair on differences of features. Unit ridge,
fixed for all fits. No Cityscapes class translation or threshold tuning.
Geometry uses quadrant x/y differences, plus depth order and normalized
depth difference in the depth task. Soft and hard refer to the original
19-way distributions. Each control changes only the held-out teacher
features in the fitted geo_soft19 model. Shuffle averages all 12 ordered
choices of distinct quadrants, including the original assignment.

Accuracy gives ties half credit. Cell and class-pair macro averages give
one vote per represented cell or unordered class pair in the stratum.
Unseen class pairs remain in all denominators at chance. Repaired and
broken points are positive and negative changes vs geometry alone.
These are training-set diagnostics, not deployment or downstream mIoU.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_teacher_edges as edges
from tools.eval.forecast_priorocc_mini import DYNAMIC

b = edges.bench
METHODS = ('chance', 'geometry', 'soft19', 'geo_hard19', 'geo_soft19',
           'swap', 'shuffle', 'shift')


def examples(soft, hard, hits, frame, scene):
    """Compute ordered covariates independently of the unknown class order."""
    def quadrants(values):
        return b.subcell.quadrants(values).permute(0,3,4,1,2).reshape(-1,4,19).numpy()
    n, _, height, width = soft.shape
    if height % 2 or width < 4 or width % 2 or (hard.sum(1)!=64).any():
        raise ValueError('Expected 8x8 pixel counts with adjacent stride-16 cells')
    if (soft.float().sum(1)-1).abs().max()>.002 or not torch.isfinite(soft).all():
        raise ValueError('Expected normalized probabilities')
    qs = quadrants(soft.float()/soft.float().sum(1,keepdim=True))
    qh = quadrants(hard.float()/64)
    depth, category = (v.numpy() for v in hits)
    valid, different, _ = edges.outcomes(hits)
    pair, pixel = np.nonzero(valid & different)
    i, j = np.triu_indices(4,1)
    a, z = i[pair], j[pair]
    first, second = category[a,pixel], category[z,pixel]
    delta = depth[a,pixel]-depth[z,pixel]
    xy = np.stack((a//2-z//2, a%2-z%2),1)
    neighbor = pixel + np.where(pixel%(width//2)==width//2-1,-1,1)
    return dict(cell=frame*(n*height*width//4)+pixel,
                scene=np.full(len(pair),scene), pair=pair,
                lo=np.minimum(first,second), hi=np.maximum(first,second),
                sign=np.where(first<second,1.,-1.), delta=delta,
                geometry=np.column_stack((xy,np.sign(delta),delta/b.D_BINS)),
                soft=qs[pixel], hard=qh[pixel,a]-qh[pixel,z],
                shift=qs[neighbor,a]-qs[neighbor,z])


def fit(x, y):
    """No intercept. Reversing both the pair and its label leaves the fit unchanged."""
    x = np.asarray(x,dtype=np.float64)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@y)


def credit(pred, truth):
    # Avoid treating round-off in cancelling contrasts as a confident decision.
    return .5 + .5*np.sign(np.where(np.abs(pred)<1.e-12,0.,pred)*truth)


def predict(data, use, depth):
    """Out-of-scene predictions in original sample order."""
    scene = data['scene']
    code = data['lo']*17+data['hi']
    score = np.full((len(use),len(METHODS)),.5)
    supported = np.zeros(len(use),bool)
    index = np.flatnonzero(use)
    index = index[np.argsort(code[index])]
    rows = np.split(index,np.flatnonzero(np.diff(code[index]))+1)
    left,right = np.triu_indices(4,1)
    for ids in rows:
        if not len(ids):
            continue
        pair = data['pair'][ids]
        geometry = data['geometry'][ids,:4 if depth else 2]
        soft = data['soft'][ids].astype(np.float64)
        order = np.arange(len(ids))
        q = soft[order,left[pair]]-soft[order,right[pair]]
        x = np.column_stack((geometry,q))
        hard = np.column_stack((geometry,data['hard'][ids]))
        y = data['sign'][ids]
        for held in np.unique(scene[ids]):
            test = scene[ids] == held
            train = ~test
            if not train.any():
                continue
            dest = ids[test]
            supported[dest] = True
            g = geometry[test] @ fit(geometry[train],y[train])
            s = q[test] @ fit(q[train],y[train])
            h = hard[test] @ fit(hard[train],y[train])
            w = fit(x[train],y[train])
            prior = geometry[test] @ w[:-19]
            assigned = q[test] @ w[-19:]
            shifted = data['shift'][dest] @ w[-19:]
            actual = y[test]
            score[dest,1:6] = credit(np.stack((g,s,h,prior+assigned,prior-assigned),1),actual[:,None])
            response = soft[test] @ w[-19:]
            diff = response[:,left]-response[:,right]
            shuffled = prior[:,None]+np.column_stack((diff,-diff))
            score[dest,6] = credit(shuffled,actual[:,None]).mean(1)
            score[dest,7] = credit(prior+shifted,actual)
    return score, supported


def grouped_mean(x, groups):
    keys, inverse, count = np.unique(groups,return_inverse=True,return_counts=True)
    return len(keys),(x/count[inverse,None]).sum(0)/len(keys)


def report(data, names):
    lo,hi = data['lo'],data['hi']
    a,z = np.isin(lo,DYNAMIC),np.isin(hi,DYNAMIC)
    gap = np.abs(data['delta'])
    groups = dict(all=lo>=0,dynamic8=a|z, dynamic_static=a^z, both_dynamic=a&z,
                  both_static=~(a|z), car=(lo==4)|(hi==4), pedestrian=(lo==7)|(hi==7),
                  bicycle=(lo==2)|(hi==2), motorcycle=(lo==6)|(hi==6),
                  truck=(lo==10)|(hi==10), gap_ge4=gap>=4, gap_lt4=gap<4,
                  dynamic_gap_ge4=(a|z)&(gap>=4), same_depth=gap==0)
    for depth in (False,True):
        eligible = gap>0 if depth else lo>=0
        score, supported = predict(data,eligible,depth)
        for s, scene in enumerate([*names,'all']):
            scope = eligible if scene=='all' else eligible & (data['scene']==s)
            for key, rows in groups.items():
                use = scope & rows
                if not use.any():
                    continue
                x = score[use]
                ncell, cell_mean = grouped_mean(x,data['cell'][use])
                nclasses, class_mean = grouped_mean(x,lo[use]*17+hi[use])
                acc = x.mean(0)
                gain = x-x[:,1:2]
                repaired = gain.clip(min=0).mean(0)
                broken = (-gain).clip(min=0).mean(0)
                for k, method in enumerate(METHODS):
                    yield dict(scene=scene,task='depth' if depth else 'quadrant',group=key,
                               method=method,pairs=len(x),cells=ncell,class_pairs=nclasses,
                               supported=int(supported[use].sum()),accuracy_pct=100*acc[k],
                               equal_cell_pct=100*cell_mean[k],equal_class_pair_pct=100*class_mean[k],
                               delta_pp=100*(acc[k]-acc[1]),repaired_pp=100*repaired[k],
                               broken_pp=100*broken[k])


@torch.inference_mode()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    path = Path('work_dirs/v106_teacher.pt')
    manifest = json.loads(Path('experiment_reports/v106_teacher_cache.json').read_text())
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != manifest['cache_sha256']:
        raise ValueError('Mismatched 19-class cache')
    cache = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train = edges.check(cache, pack)
    names = sorted({pack['scenes'][i] for i in train})
    if len(names)!=6:
        raise ValueError('Expected six training scenes')
    parts = []
    for row, i in enumerate(train):
        scene = names.index(pack['scenes'][i])
        if row%40==0:
            print('Train only',row,names[scene],flush=True)
        points = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
            labels = torch.from_numpy(gt['semantics'])
            visible = torch.from_numpy(gt['mask_camera'].astype(bool))
        hits = b.surface.quadrant_hits(points,labels,visible,b.GRID_CFG)
        parts.append(examples(cache['soft'][row],cache['hard'][row],hits,row,scene))
    data = {key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    del parts
    rows = list(report(data,names))
    with out.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote',out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v107_pairing.csv'))
    run(parser.parse_args().out)
