"""Per-image semantic ingredients for motion learning with log isolation.

One classifier per fold is used on both sides of that fold. In particular
even the observations used for learning the motion ranker cannot come
from priors trained on that ranker's held-out recording.
"""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v265 as source, cross_v262 as prior
x,digest,require,f = prior.x,prior.digest,prior.require,prior.field
ROOT = Path('work_dirs/v268_context')
OUT = Path('experiment_reports/v268_context.json')


def dependencies():
    paths = [Path(__file__),Path(source.__file__),source.OUT/'summary.json',Path(f.__file__),x.f.labels.REPORT]
    return {**prior.input_files(['pyramid']),**{str(k):digest(k) for k in paths}}


def read(fold,kind,train,hold,root=ROOT,out=OUT):
    meta = json.loads(out.read_text())
    info = meta['folds'][str(fold)]
    require(meta['inputs']==dependencies() and info['train']==train and info['hold']==hold,
            'Wrong semantic context split')
    filename = root/f'{fold}_{kind}.npy'
    require(info[kind]==digest(filename),'Corrupt per-frame context')
    return np.load(filename,allow_pickle=False,mmap_mode='r')


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Fresh data only')
    original,_ = x.f.labels.open_train()
    (prob,_,_),_ = x.f.labels.load(original)
    data = prior.select(original,'pyramid')
    folds = x.outer.grouping(data)
    info = {}
    start = time.monotonic()
    args.work.mkdir(parents=True)
    points = f.centers(2,'cpu')
    for fold in range(4):
        train,hold = x.outer.split(data,folds,fold)
        priors = {k:source.load(k,fold,train,hold,6,'cpu') for k in args.kinds}
        fields = {k:np.lib.format.open_memmap(args.work/f'{fold}_{k}.npy',mode='w+',
            dtype=np.float16,shape=(242,100,100,17)) for k in args.kinds}
        for j in range(len(data.ids)):
            img,k,e = x.c.frame(data,j,'cpu')
            xyz = x.t.space.frustum(k,e)
            _,ok = x.f.labels.cell_indices(xyz)
            rays = f.lookup(points,k,e)
            p,active = map(x.o.flatten,(x.o.images(prob[j],xyz.shape[:-1]),ok))
            for label,net in priors.items():
                z,a = map(x.o.flatten,net(prior.separate(img)[1],xyz))
                trace = f.trace(rays,p,z,a,active,'paired')
                value = trace[:,:17].reshape(100,100,8,17).square().sum(2)
                require(torch.isfinite(value).all(),'Nonfinite observation')
                fields[label][j] = value.numpy()
        rec = dict(train=train,hold=hold)
        for label in args.kinds:
            fields[label].flush()
            del fields[label]
            rec[label] = digest(args.work/f'{fold}_{label}.npy')
        info[fold] = rec
        print(fold,round(time.monotonic()-start,1),flush=True)
    args.out.write_text(json.dumps(dict(inputs=dependencies(),folds=info,kinds=args.kinds,
                        tokens=list(data.geometry['tokens'])),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--kinds',nargs='+',choices=source.MODES,default=['center','presence'])
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
