"""Construct *training-only* 2D semantic and depth-conditional role targets.

Only six training scenes are opened. A separate model predicts the marginals
and roles before the lift at test time. No lookup uses a future frame.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import ownership_v221 as o, temporal_v211 as t

space = t.space
require,digest = t.require,t.cache.digest
ROOT = Path('work_dirs/v221_rays')
REPORT = Path('experiment_reports/v221_train.json')
IGNORE = 255
GROUND = (11,12,13,14)
PRETRAIN_SEEDS = (0,1)


def cell_indices(xyz):
    x = ((xyz-xyz.new_tensor([-40.,-40.,-1.]))/.4).floor().long()
    good = ((x>=0)&(x<x.new_tensor([200,200,16]))).all(-1)
    idx = x[...,0]*3200+x[...,1]*16+x[...,2]
    return idx.masked_fill(~good,0),good


def targets(xyz,y,mask):
    if (xyz.ndim!=5 or len(xyz)!=6 or xyz.size(-1)!=3 or mask.shape!=y.shape
            or y.shape!=(200,200,16) or mask.dtype!=torch.bool):
        raise ValueError('Expected one six-view frame with current 3D training supervision')
    index,valid = cell_indices(xyz)
    labels = y.flatten()[index].long()
    use = valid & mask.flatten()[index] & (labels>=0) & (labels<17)
    yy = labels.masked_fill(~use,IGNORE).byte()
    return o.flatten(yy),o.flatten(valid)


def movable(y):
    return ((2<=y)&(y<=7))|(y==9)|(y==10)


def marginals(y,p):
    """One soft semantic label per supported ray. p is a frozen depth distribution."""
    use = y<17
    w = p.float().sqrt()*use
    w = w / w.sum(-1,keepdim=True).clamp_min(1.e-20)
    target = w.new_zeros((len(y),18))
    target.scatter_add_(1,y.long().clamp(max=17),w)
    return target[:,:17],w


def statistics(y,p,valid):
    use = y<17
    seen = use.any(-1)
    m = movable(y)
    other = use & ~m
    mix = m.any(-1) & other.any(-1)
    total = (p*valid).sum().item()
    labels,w = marginals(y,p)
    roles = labels[:,o.MOVABLE].sum(-1)
    intersection = torch.minimum((p*m).sum(-1),(p*other).sum(-1))
    return dict(rays=len(y),active=int(valid.any(-1).sum()),visible=int(seen.sum()),
                multicolor=int(((labels>0).sum(-1)>1).sum()),movable=int(m.any(-1).sum()),
                mobile_static=int(mix.sum()),balanced_roles=int(((roles>.1)&(roles<.9)).sum()),
                car_ground=int(((y==4).any(-1)&((y>=11)&(y<=14)).any(-1)).sum()),
                occupied_sites=int(use.sum()),total_mass=total,observed_mass=(p*use).sum().item(),
                mixed_ray_mass=(p*valid*mix[:,None]).sum().item(),
                minority_observed_mass=intersection.sum().item())


def open_train():
    pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    pack = {k:pack[k] for k in ('gt_paths','scenes','has_prev')}
    data = t.split_data('train',pack)
    require(len(data.ids)==242 and len(data.anchors)==206 and len(set(data.scenes))==6,
            'Not the original mini train split')
    return data,pack


def load(train,root=ROOT,report=REPORT,check=True):
    rec = json.loads(report.read_text())
    require(rec['archive']==digest(t.cache.REPORT) and rec['program']==digest(Path(__file__))
            and rec['tokens']==list(train.geometry['tokens']) and train.name=='train','Wrong target cache')
    arrays = []
    for name,dtype in [('p',np.float32),('y',np.uint8),('valid',np.bool_)]:
        path = root/(name+'.npy')
        require(not check or digest(path)==rec['sha'][name],'Damaged train rays')
        x = np.load(path,mmap_mode='c',allow_pickle=False)
        require(x.shape==(242,4224,88) and x.dtype==dtype,'Bad target array')
        arrays.append(torch.from_numpy(x))
    return arrays,rec


@torch.no_grad()
def main(args):
    require(not args.root.exists() and not args.report.exists(),'Do not overwrite training supervision')
    torch.set_num_threads(1)
    ref = t.cache.ref.Reference(args.source).eval()
    train,pack = open_train()
    labels,masks = t.train.score_targets(pack,train.ids)
    args.root.mkdir(parents=True)
    arrays = {name:np.lib.format.open_memmap(args.root/(name+'.npy'),'w+',dtype=dtype,shape=(242,4224,88))
              for name,dtype in [('p',np.float32),('y',np.uint8),('valid',np.bool_)]}
    rows = []
    for j,i in enumerate(train.ids):
        k,e = (torch.as_tensor(train.geometry[v][j:j+1]) for v in ('K','lidar'))
        xyz = space.frustum(k,e)
        depth,_ = space.distributions(ref,train.features[j])
        p = o.flatten(depth)
        y,valid = targets(xyz,labels[i],masks[i])
        require(not ((y<17)&~valid).any() and torch.isfinite(p).all().item(),'Bad input')
        for key,x in [('p',p),('y',y),('valid',valid)]:
            arrays[key][j] = x.numpy()
        rows.append(dict(scene=str(train.scenes[j]),**statistics(y,p,valid)))
        if j%40==0:
            print(j,rows[-1],flush=True)
    for array in arrays.values():
        array.flush()
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k!='scene'}
    print(totals)
    info = dict(archive=digest(t.cache.REPORT),source=ref.signature['checkpoint'],
                program=digest(Path(__file__)),camera_clock='lidar',training_only=True,
                sha={k:digest(args.root/(k+'.npy')) for k in arrays},totals=totals,
                tokens=list(train.geometry['tokens']),per_frame=rows)
    args.report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--root',type=Path,default=ROOT)
    a.add_argument('--report',type=Path,default=REPORT)
    main(a.parse_args())
