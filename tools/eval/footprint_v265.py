"""Training only. Define support at the angular scale the 2D prior can see.

Each occupied, camera-visible voxel center votes for its class in the four
neighboring image cells of each covering camera. Across projected voxels of
the same class take a maximum, so a thick wall never outvotes a thin pole
merely by putting more samples behind the visible surface.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import frustum_v262 as f, cross_v255 as x, audit_v211 as save
require,digest = x.require,x.digest
WORK = Path('work_dirs/v265_footprint')
OUT = Path('experiment_reports/v265_footprint')


def spread(sites,labels):
    if labels.shape!=(sites.size,) or labels.dtype!=torch.long or labels.numel() and (
            labels.min()<0 or labels.max()>=17):
        raise ValueError('Need true classes of occupied queries')
    indices = sites.rays*17+labels[sites.cell,None]
    out = sites.coeff.new_zeros(4224*17)
    out.scatter_reduce_(0,indices.flatten(),sites.coeff.flatten(),reduce='amax',include_self=True)
    return out.reshape(4224,17)


def angles(centers,k,e,y,mask):
    if mask.shape!=y.shape or tuple(y.shape)!=(200,200,16):
        raise ValueError('Different occupancy geometry')
    use = mask.flatten().bool()&(y.flatten()<17)
    label = y.flatten()[use].long()
    loc = f.lookup(centers[use],k,e)
    support = spread(loc,label)
    require(support.min()>=0. and support.max()<=1.,'Invalid bilinear vote')
    return support


def load(work=WORK,out=OUT):
    meta = json.loads((out/'checks.json').read_text())
    for name,sha in meta['inputs'].items():
        require(digest(Path(name))==sha,'Mismatched angular supervision')
    path = work/'targets.pt'
    require(digest(path)==meta['hash'],'Corrupted angular support')
    return torch.load(path,map_location='cpu',weights_only=True),meta


@torch.no_grad()
def main(args):
    require(not args.out.exists() and not args.work.exists(),'Use a new label archive')
    torch.set_num_threads(1)
    data,pack = x.f.labels.open_train()
    folds = x.outer.grouping(data)
    (p,labels,_),_ = x.f.labels.load(data)
    gt,masks = x.t.train.score_targets(pack,data.ids)
    pts = f.centers(1,'cpu')
    targets = []
    counts = []
    for j,i in enumerate(data.ids):
        k,e = (torch.as_tensor(data.geometry[name][j:j+1]) for name in ('K','lidar'))
        broad = angles(pts,k,e,gt[i],masks[i])
        thin,_ = x.f.labels.marginals(labels[j],p[j])
        targets.append(broad)
        for c in range(17):
            t = thin[:,c]>0
            b = broad[:,c]>0
            counts.append(dict(frame=j,fold=int(folds[j]),category=c,thin=int(t.sum()),wide=int(b.sum()),
                               shared=int((t&b).sum()),thin_mass=float(thin[:,c].sum()),
                               wide_mass=float(broad[:,c].sum())))
        if j%60==0:
            print(j,flush=True)
    args.work.mkdir(parents=True)
    args.out.mkdir(parents=True)
    path = args.work/'targets.pt'
    torch.save(torch.stack(targets),path)
    save.write(args.out/'support.csv',counts)
    files = [Path(__file__),Path(f.__file__),Path(x.f.labels.__file__),x.f.labels.REPORT,
             x.t.cache.REPORT,x.outer.REPORT]
    rec = dict(inputs={str(k):digest(k) for k in files},hash=digest(path),frames=list(data.geometry['tokens']),
               support=digest(args.out/'support.csv'),train_only=True)
    (args.out/'checks.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
