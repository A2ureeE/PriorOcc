"""Training-only visible ray crossings including free observations and M1 offsets.

Voxels are unique within one observation. The list of ray hits is stored
separately and may contain multiple cameras, or two bins of the same ray.
Labels, visibility and base logits may be read by the fitting loss only.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
from time import monotonic

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v264 as common, project_v259 as lift, match_v277 as model_defs

x,t,o = common.x,common.x.t,common.x.o
ref,require,digest = x.f.labels,common.require,common.digest
ROOT = Path('work_dirs/v283_surfaces')
OUT = Path('experiment_reports/v283_targets.json')


def files():
    paths = [Path(f.__file__) for f in (ref,lift,common,common.visual,model_defs,t.space,t.cache.ref)]
    paths += [ref.REPORT,t.cache.REPORT,Path(__file__)]
    return {str(p):digest(p) for p in paths}


def select(location,valid,truth,visible):
    if (truth.shape!=visible.shape or visible.dtype!=torch.bool or valid.dtype!=torch.bool
            or location.shape!=valid.shape or location.ndim!=2):
        raise ValueError('Unregistered depth samples')
    y = truth.flatten()
    mask = visible.flatten() & (y<18)
    take = (valid & mask[location]).flatten().nonzero().flatten()
    sites,where,count = torch.unique(location.flatten()[take],return_inverse=True,return_counts=True)
    return take,sites,where,count,y[sites]


def load(j,entry,root=ROOT):
    path = root/(str(j)+'.npz')
    require(digest(path)==entry['sha'],'Changed training target')
    with np.load(path,allow_pickle=False) as f:
        data = {k:torch.from_numpy(v) for k,v in f.items()}
    require(len(data['hits'])==entry['crossings'] and len(data['label'])==entry['voxels'],
            'Changed target population')
    return data


def read(data,out=OUT):
    report = json.loads(out.read_text())
    rows = report['frames']
    require(report['inputs']==files() and len(rows)==242 and data.name=='train' and
            all(item['token']==token for item,token in zip(rows,data.geometry['tokens'])),
            'Not the original training observations')
    return rows


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    require(not args.root.exists() and not args.out.exists(),'Empty target directory required')
    model = t.cache.ref.Reference(args.source).eval()
    data,pack = ref.open_train()
    (depth,target,valid),origin = ref.load(data)
    require(origin['source']==model.signature['checkpoint'],'M1 changed')
    gt,masks = t.train.score_targets(pack,data.ids)
    rows = []
    args.root.mkdir(parents=True)
    start = monotonic()
    prior = model_defs.NoPrior()
    for j,i in enumerate(data.ids):
        image,k,e = x.c.frame(data,j,'cpu')
        mat = lift.obtain(model,prior,image,k,e)
        visual = common.visual.distribute(mat,'blind')
        logits = model.spatial(visual)[0]
        torch.testing.assert_close(o.flatten(mat.p),depth[j],rtol=1.e-4,atol=2.e-6)
        require(torch.equal(mat.valid,valid[j]),'Different camera grid')
        hits,sites,inverse,count,y = select(mat.loc,mat.valid,gt[i],masks[i])
        # Every previous non-empty target must be reproduced, including
        # repeated visits, while every added target must be visibly free.
        before = target[j].flatten()
        expected = before.clone().fill_(255)
        expected[hits] = y[inverse].to(expected.dtype)
        expected[expected==17] = 255
        require(torch.equal(before,expected) and len(y)>0 and int(count.sum())==len(hits),'Supervision changed')
        z = logits.reshape(-1,18)[sites].half()
        require(torch.isfinite(z).all() and y.max()<=17,'Invalid reference')
        path = args.root/(str(j)+'.npz')
        np.savez(path,hits=hits.int().numpy(),where=inverse.int().numpy(),count=count.int().numpy(),
                 site=sites.int().numpy(),label=y.byte().numpy(),logits=z.numpy())
        rows.append(dict(token=str(data.geometry['tokens'][j]),sha=digest(path),
                         crossings=len(hits),voxels=len(y),free=int((y==17).sum()),
                         visible=int((masks[i]&(gt[i]<18)).sum()),peak=int(count.max())))
        if j%30==0:
            print(j,round(monotonic()-start,1),len(hits),len(y),flush=True)
    info = dict(frames=rows,inputs=files(),source=model.signature['checkpoint'],threads=args.threads,
                seconds=monotonic()-start,training_only=True)
    args.out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args())
