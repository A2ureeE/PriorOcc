"""Camera-only, single-view-time observations for testing semantic motion.

These are compact summaries of existing network intermediates. They do
not contain truth, future information, object identities or box features.
Training recordings have their own log held out of each deployed prior.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import project_v259 as project
x,require,digest = project.x,project.require,project.digest
WORK = Path('work_dirs/v266_observations')
OUT = Path('experiment_reports/v266_observations.json')


def describe(mat,logits):
    """Coordinates are XY in the ego frame. Each cell is centered on its own grid."""
    if logits.shape!=(200,200,16,18) or mat.original.shape!=(1,64,200,200):
        raise ValueError('Expected full six-view observation')
    p = logits.softmax(-1)
    support = mat.field[:,:17].float().reshape(100,100,8,17).square().sum(2)
    # Compress appearance to the same 0.8m grid as the semantic trace.
    image = F.avg_pool2d(mat.original,2,2)[0].permute(2,1,0)
    surface = p[...,11:15].sum(3)
    category = torch.as_tensor(x.o.MOVABLE,device=p.device)
    acts = p.index_select(3,category).sum(3)
    return dict(peak=p[...,:17].amax(2).half(),body=acts.half(),surface=surface.half(),
                car=p[...,4].half(),ped=p[...,7].half(),labels=p.half().argmax(-1).byte(),
                image=image.half(),semantic=support.half())


def programs():
    modules = (x,x.t.space,x.f,x.tr,x.o,x.geo,project,x.outer)
    files = [Path(m.__file__) for m in modules]+[Path(__file__),x.t.cache.REPORT,x.outer.REPORT,x.f.REPORT]
    return {str(path):digest(path) for path in files}


def read(name,out=OUT):
    rec = json.loads(out.read_text())
    require(rec['files']==programs() and name in rec['subsets'],'Incompatible feature archive')
    return rec['subsets'][name]


def load(name,j,rec,work=WORK):
    path = work/name/(str(j)+'.npz')
    require(rec['frames'][j]['sha']==digest(path),'Corrupt observation')
    with np.load(path,allow_pickle=False) as data:
        return {k:torch.from_numpy(data[k]) for k in data.files}


@torch.inference_mode()
def main(args):
    require(not args.work.exists() and not args.out.exists(),'Use a fresh export')
    model = x.backbone(args.source)
    subset = {}
    for name in ('train','test'):
        geometry,features = x.t.cache.load(name)
        if name=='train':
            data,_ = x.f.labels.open_train()
            folds = x.outer.grouping(data)
            priors = {fold:x.outer.load(fold,data,*x.outer.split(data,folds,fold)) for fold in range(4)}
        else:
            folds = np.full(len(features),-1)
            priors = {-1:x.f.load(0).cuda().eval().requires_grad_(False)}
        folder = args.work/name
        folder.mkdir(parents=True)
        rows = []
        for j,image in enumerate(features):
            k,e = (torch.as_tensor(geometry[key][j:j+1],device='cuda') for key in ('K','lidar'))
            mat = project.obtain(model,priors[int(folds[j])],image.cuda(),k,e)
            logits = model.spatial(mat.original)[0]
            tensors = describe(mat,logits)
            packet = {key:xv.cpu().numpy() for key,xv in tensors.items()}
            require(all(np.isfinite(v).all() for v in packet.values()),'Non-finite features')
            path = folder/(str(j)+'.npz')
            np.savez(path,**packet)
            rows.append(dict(token=str(geometry['tokens'][j]),scene=str(geometry['scenes'][j]),
                             sha=digest(path),held_out=int(folds[j])))
            if j%60==0:
                print(name,j,flush=True)
        subset[name] = dict(frames=rows,bytes=sum(p.stat().st_size for p in folder.iterdir()))
        del geometry,features,priors
    rec = dict(files=programs(),source=model.signature['checkpoint'],subsets=subset,projection='all_restore')
    args.out.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
