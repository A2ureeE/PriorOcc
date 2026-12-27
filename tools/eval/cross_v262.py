"""Map prior samples onto the volume before reading out the shared BEV trunk."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import gc
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import frustum_v262 as field, train_v261 as taps, cross_v260 as previous
x,require,digest = previous.x,previous.require,previous.digest


class Combined:
    """FPN and a simultaneous second output of the same encoder for offline tests."""
    def __init__(self,fpn,layer):
        self.fpn = fpn
        self.prior = taps.taps.read(layer)
        require(self.fpn.shape==self.prior.shape,'Different ray populations')

    def __getitem__(self,index):
        return torch.stack([self.fpn[index],self.prior[index]])


def select(data,layer):
    if layer not in taps.taps.LAYERS:
        return data
    return SimpleNamespace(**{**vars(data),'features':Combined(data.features,layer)})


def input_files(kinds):
    paths = [Path(field.__file__),Path(__file__),Path(taps.__file__),Path(taps.taps.__file__)]
    if set(kinds).intersection(taps.taps.LAYERS):
        paths.extend([taps.taps.OUT,taps.OUT/'summary.json'])
    return {**previous.input_files(),**{str(path):digest(path) for path in paths}}


def load(kind,fold,train,hold,epoch,device='cuda'):
    if kind in taps.taps.LAYERS:
        return taps.load(kind,fold,train,hold,epoch,device)
    return previous.load(kind,fold,train,hold,epoch,device)


def decode(arm):
    mode,kind,ep = arm.split('-')
    require(mode in ('original',*field.MODES) and ep in ('1','3','6'),'Unexpected projection')
    if kind not in taps.taps.LAYERS:
        previous.decode('same-'+kind+'-'+ep)
    return mode,kind,int(ep)


def separate(image):
    if image.ndim==5:
        base,sem = image.unbind(0)
        return base,sem
    return image,image


class View:
    def __init__(self,model,prior,mode):
        self.model,self.prior,self.mode = model,prior,mode

    def __call__(self,image,k,e):
        base,sem = separate(image)
        xyz = x.t.space.frustum(k,e)
        p,v = x.t.space.distributions(self.model,base)
        z,a = self.prior(sem,xyz)
        loc,ok = x.f.labels.cell_indices(xyz)
        if self.mode=='original':
            trace = x.tr.reduce(*map(x.o.flatten,(p,ok,loc,z,a)),'paired',2)
        else:
            values = field.inputs(k,e,xyz,p,z,a,ok)
            trace = field.trace(*values,self.mode)
        grid = x.geo.pool(xyz,p,v,'all_restore',None)
        return self.model.spatial(grid)[0],trace.half()


def main(args):
    work = [(v,*decode(v)) for v in args.arms]
    require(not args.out.exists() and len(set(args.arms))==len(work),'Use an empty directory')
    model = x.backbone(args.source)
    original,pack = x.f.labels.open_train()
    gt = x.t.train.score_targets(pack,original.ids)
    folds = x.outer.grouping(original)
    kinds = list(dict.fromkeys(v[2] for v in work))
    programs = input_files(kinds)
    for kind in kinds:
        data = select(original,kind)
        for fold in args.folds:
            train,hold = x.outer.split(data,folds,fold)
            for arm,mode,source,epoch in work:
                if kind!=source:
                    continue
                start = time.monotonic()
                prior = load(kind,fold,train,hold,epoch)
                obs = View(model,prior,mode)
                heads,training = x.fit(obs,data,x.subset(data,gt,train),train,x.t.SEEDS,modes=('only_prior',))
                names,counts = x.score(obs,data,x.subset(data,gt,hold),hold,heads)
                rec = dict(arm=arm,source=model.signature['checkpoint'],seeds=x.t.SEEDS,inputs=programs,
                           average_positions=False,elapsed=time.monotonic()-start,prior=kind,epoch=epoch)
                x.save(args.out/arm/str(fold),data,fold,train,hold,names,counts,training,rec)
                print(fold,arm,round(rec['elapsed'],1),flush=True)
                gc.collect()
        del data


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    main(p.parse_args())
