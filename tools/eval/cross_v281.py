"""M1 path-head baselines, plus same-budget location and semantic controls."""
from argparse import ArgumentParser
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import gc
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v273 as runs

view,bank,x,lift = runs.control,runs.bank,runs.x,runs.lift
t,o,require,digest = x.t,x.o,x.require,x.digest
ARMS = ('m1','release','low','appearance','uniform','global','scramble','uncoupled','backwards')
CONTROLS = ('uniform','global','scramble','uncoupled','backwards')


def field(z,a,name):
    if name not in CONTROLS and name not in ARMS:
        raise ValueError('Unknown spatial control')
    if z.ndim!=2 or z.shape[1]!=17 or a.shape!=(len(z),88) or len(z)%6:
        raise ValueError('Expected matching image rays')
    if name=='uniform':
        return torch.zeros_like(z),torch.full_like(a,.5),'independent'
    if name=='global':
        q = z.softmax(1).reshape(6,-1,17).mean(1,keepdim=True)
        u = a.reshape(6,-1,88).mean(1,keepdim=True)
        return (q.clamp_min(1.e-20).log().expand(-1,len(z)//6,-1).reshape_as(z),
                u.expand(-1,len(z)//6,-1).reshape_as(a),'paired')
    if name=='scramble':
        def shift(y):
            if len(y)!=4224:
                raise ValueError('Half-width shift assumes six 16 x 44 maps')
            return y.reshape(6,16,44,-1).roll(22,2).reshape_as(y)
        return shift(z),shift(a),'paired'
    mode = {'backwards':'reverse','uncoupled':'independent'}.get(name,'paired')
    return z,a,mode


class View:
    def __init__(self,model,prior,arm):
        self.net,self.prior,self.arm = model,prior,arm

    def __call__(self,frame,k,e):
        base,pyramid = view.prev.separate(frame)
        if self.arm=='release':
            # No student needed even for constructing the baseline probe.
            raw = t.space.predict(self.net,base,k,e)[0]
            return raw,raw.new_zeros((80000,20),dtype=torch.float16)
        mat = lift.obtain(self.net,lambda _,xyz:self.prior(pyramid,xyz),base,k,e)
        if self.arm=='m1':
            grid = t.space.pool(t.space.locations(t.space.frustum(k,e)),mat.p,mat.x)
        elif self.arm=='low':
            grid = mat.original
        else:
            grid = view.visual.distribute(mat,'blind')
        cue = mat.field
        if self.arm in CONTROLS:
            z,a,mode = field(mat.z,mat.a,self.arm)
            cue = x.tr.reduce(o.flatten(mat.p),mat.valid,mat.loc,z,a,mode,2).half()
        return self.net.spatial(grid)[0],cue


def same_clock(data,public=False):
    if not public:
        return data
    return SimpleNamespace(**{**vars(data),'geometry':{**data.geometry,'lidar':data.geometry['public']}})


def replay(arm,fold,labels,cm):
    checks = {}
    if arm not in ('low','appearance'):
        return checks
    key = 'same' if arm=='low' else 'blind'
    for mode,kind in [('base','self'),('only_prior','pyramid')]:
        folder = Path('experiment_reports/v264')/(key+'-original-'+kind)/str(fold)
        record = json.loads((folder/'record.json').read_text())
        require(digest(folder/'counts.npz')==record['counts'],'Changed reference')
        with np.load(folder/'counts.npz',allow_pickle=False) as old:
            for s in t.SEEDS:
                name = mode+str(s)+'-history'
                a = old['cm'][list(old['modes']).index(name)].astype(np.int64)
                b = cm[labels.index(name)]
                np.testing.assert_array_equal(a.sum(-1),b.sum(-1))
                low = int(np.abs(a-b).sum()//2)
                require(low/a.sum()<.0005,'Unmatched archived baseline')
                checks[name] = dict(minimum=low,count=int(a.sum()),reference=record['counts'])
    return checks


def main(args):
    require(not args.out.exists() and len(args.arms)==len(set(args.arms)),'New experiment only')
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    labels = t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    tapped = view.prev.select(data,'pyramid')
    files = {**runs.source_files(),str(Path(__file__)):digest(Path(__file__))}
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        gt = x.subset(data,labels,hold)
        schedule = bank.prepare_train(data,x.subset(data,labels,train),train,t.SEEDS)
        valid = bank.prepare_eval(data,gt,hold)
        prior = runs.previous.fitted.load('center',fold,train,hold)
        for arm in args.arms:
            start = time.monotonic()
            current = same_clock(tapped,arm=='release')
            modes = ('base',) if arm=='release' else (('only_prior',) if arm in CONTROLS else x.BOTH)
            obs = View(model,prior,arm)
            heads,training = bank.fit(obs,current,schedule,modes=modes)
            fit = time.monotonic()-start
            names,cm = bank.score(obs,current,valid,heads,verify=gt)
            checks = replay(arm,fold,names,cm)
            meta = dict(source=model.signature['checkpoint'],arm=arm,inputs=files,seeds=t.SEEDS,
                        average_positions=False,prior='center',epoch=6,fit=fit,elapsed=time.monotonic()-start,
                        clock='public' if arm=='release' else 'lidar',checked=checks)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,cm,training,meta)
            print(fold,arm,round(fit,2),round(meta['elapsed'],2),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--folds',nargs='+',type=int,choices=range(4),default=list(range(4)))
    main(p.parse_args())
