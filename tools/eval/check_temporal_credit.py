"""Training-only origin consistency and a one-frame temporal backward check."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import temporal_credit as tc, forecast_paths as fp


def audit(windows):
    x = torch.stack(list(windows.values())).cpu().numpy()
    if x[...,4:].max()>=18 or x[...,4:].min()<-1:
        raise ValueError('Expected visible classes 0..17 or signed unknown')
    for k in range(5):
        step = x[:,k].reshape(-1,6)
        y = step[:,3]
        a,b = step[:,4:6].T
        a = np.where(step[:,0]<0,-2,a)
        if k==0 and not np.array_equal(a,y):
            raise ValueError('t0 world route has moved')
        for name,mask in [('all',y>=0),('occupied',y<17),('dynamic8',np.isin(y,[2,3,4,5,6,7,9,10])),
                          ('car',y==4),('ped',y==7),('free',y==17)]:
            for route,source in [('world',a),('local',b)]:
                counts = dict(matched=source==y,contradiction=(source>=0)&(source!=y),
                              unknown=source==-1,outside=source==-2)
                row = {key:int((flag & mask).sum()) for key,flag in counts.items()}
                n = int(mask.sum())
                if sum(row.values())!=n:
                    raise ValueError('Incomplete source classification')
                yield dict(step=k,group=name,route=route,n=n,**row,
                           both_match=int((mask & (a==y) & (b==y)).sum()),
                           any_match=int((mask & ((a==y)|(b==y))).sum()),
                           neither_compatible=int((mask & (b>=0) & (b!=y) &
                                                      ((a==-2)|((a>=0)&(a!=y)))).sum()))


def run(out,cache):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(0)
    bench = fp.tr.bench
    pack,train,_,labels,masks = bench.load_mini(cache,5)
    windows = tc.prepare('guard',pack,train,labels,masks,'cpu')
    rows = list(audit(windows))
    a = next(iter(windows))
    student = bench.RealV7BenchModel('Real_v96_both',pack['depth_w'],pack['depth_b']).train()
    head = tc.make_head('cpu')
    rays = bench.make_frustum_ego(pack['s2e'][a],pack['K'][a],'cpu')
    feat = bench.frame_features(pack,a,'cpu',student.variant)
    logits,*_ = student.forward_frame(feat,None,rays,return_aux=True)
    loss = tc.loss(head,'guard',student,pack,a,logits,windows[a])
    loss.backward()
    gs = [sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
          for m in (student,student.lifter,head,head.occupancy)]
    if not student.training or not np.isfinite([loss.item(),*gs]).all() or min(gs)<=0:
        raise ValueError((loss,gs))
    print('anchor,loss,absolute gradients student/lifter/head/dual',a,loss.item(),gs)
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v126_source.csv'))
    a = p.parse_args()
    run(a.out,a.cache)
