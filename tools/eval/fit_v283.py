"""Leave each recording out of camera-dependent residual calibration."""
from argparse import ArgumentParser
from pathlib import Path
import json
import time
import sys
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import targets_v283 as data, residual_v283 as logit, train_v265 as trained
from tools.eval import taps_v261 as taps, audit_v211 as utils

x,require,digest = data.x,data.require,data.digest
OUT = Path('experiment_reports/v283')
COUNT = 4096


def inputs():
    files = [Path(f.__file__) for f in (data,logit,trained,x.f,taps,x.outer)]+[
        Path(__file__),data.OUT,trained.OUT/'summary.json',data.ref.REPORT,taps.OUT]
    return {str(p):digest(p) for p in files}


def select(record,j,seed,training):
    y,z = record['label'],record['logits'].float()
    hits,where = record['hits'].long(),record['where'].long()
    if training:
        rng = np.random.default_rng(np.random.SeedSequence([283,j,seed]))
        indices = torch.from_numpy(rng.choice(len(y),min(COUNT,len(y)),replace=False))
        mask = torch.full((len(y),),-1,dtype=torch.long)
        mask[indices] = torch.arange(len(indices))
        group = mask.index_select(0,where)
        ok = group>=0
        hits,where,y,z = hits[ok],group[ok],y[indices],z[indices]
    require(torch.bincount(where,minlength=len(y)).min()>0,'Lost ray support')
    return hits,where,y,z


class Frames:
    def __init__(self,seed):
        self.data,_ = data.ref.open_train()
        self.folds = x.outer.grouping(self.data)
        self.x = taps.read('pyramid')
        self.d = x.f.directions(*(torch.from_numpy(self.data.geometry[k]) for k in ('K','lidar')))
        self.p = data.ref.load(self.data)[0][0]
        self.meta = data.read(self.data)
        self.seed = seed

    def frame(self,prior,j,training):
        packet = data.load(j,self.meta[j])
        hits,where,y,z = select(packet,j,self.seed,training)
        phi = logit.features(self.p[j])
        q = prior.rows(x.o.flatten(self.x[j]),self.d[j])[0].softmax(1)
        return phi,q,hits,where,y,z


def offset(z):
    return z[:,:17].logsumexp(1)-z[:,17]


def fitting(frames,train,prior):
    n = sum(min(COUNT,frames.meta[j]['voxels']) for j in train)
    state = torch.empty(n,17,logit.WIDTH)
    wrong = torch.empty_like(state)
    ref = torch.empty(n)
    target = torch.empty(n)
    index = 0
    for j in train:
        phi,q,hits,where,y,z = frames.frame(prior,j,True)
        region = slice(index,index+len(y))
        state[region] = logit.design(phi,q,hits,where,len(y))
        wrong[region] = logit.design(phi,logit.wrong(q),hits,where,len(y))
        ref[region] = offset(z)
        target[region] = (y!=17).float()
        index += len(y)
    require(index==n and torch.isfinite(state).all(),'Bad observations')
    fitted,record = {},{}
    for mode in logit.TASKS:
        values = wrong if mode=='shift' else state
        fitted[mode],record[mode] = logit.fit(values,ref,target,mode)
        print(mode,round(record[mode]['final'],5),record[mode]['steps'],flush=True)
    return fitted,record


def assess(frames,hold,prior,fitted):
    n = len(logit.TESTS)
    cm = np.zeros((n,len(hold),18,18),'i4')
    losses = np.empty((n,len(hold),5),'f8')
    for k,j in enumerate(hold):
        phi,q,hits,where,y,z = frames.frame(prior,j,False)
        scores = logit.infer(phi,q,hits,where,len(y),fitted)
        if not k:
            design = logit.design(phi,q,hits,where,len(y))
            for arm in ('bias','depth','class','add','joint','direct'):
                torch.testing.assert_close(scores[:,logit.TESTS.index(arm)],
                        (design*fitted[arm]).sum((1,2)),atol=3.e-5,rtol=1.e-5)
        origin = offset(z)[:,None]
        scores[:,logit.TESTS.index('direct')] -= origin[:,0]
        p = origin+scores
        true = (y!=17).float()[:,None]
        ce = torch.nn.functional.softplus((1.-2.*true)*p)
        brier = (torch.sigmoid(p)-true).square()
        losses[:,k] = torch.stack([v.sum(0,dtype=torch.float64) for v in
                            (ce,brier,scores.abs(),ce*true,ce*(1.-true))],1).numpy()
        top,label = z[:,:17].max(1)
        assigned = torch.where(top[:,None]+scores>=z[:,17:18],label[:,None],17)
        require(torch.equal(assigned[:,0],z.argmax(1)) and torch.isfinite(scores).all(),
                'Changed uncorrected prediction')
        index = assigned+y.long()[:,None]*18
        for model in range(n):
            cm[model,k] = torch.bincount(index[:,model],minlength=324).view(18,18).numpy()
    return cm,losses


def report(cm,loss,folds):
    support = cm[0].sum(-1)
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(support,cm.shape[:-1]))
    keys = [('all',folds>=0)]+[('log'+str(k),folds==k) for k in range(4)]
    rows = []
    for name,mask in keys:
        for key,mat,tally in zip(logit.TESTS,cm,loss):
            m = mat[mask].astype(np.int64).sum(0)
            hit = m.diagonal()
            iou = 100.*hit/np.maximum(1,m.sum(0)+m.sum(1)-hit)
            count = int(m.sum())
            geo = 100.*m[:17,:17].sum()/(count-m[17,17])
            l = tally[mask].sum(0)
            row = dict(split=name,model=key,n=count,free=m[17].sum(),ce=l[0]/count,brier=l[1]/count,
                       magnitude=l[2]/count,solid_ce=l[3]/m[:17].sum(),empty_ce=l[4]/m[17].sum(),
                       geo=geo,miou=iou[:17].mean(),vru=iou[[2,6,7]].mean(),bike=iou[2],moto=iou[6],
                       ped=iou[7],tp=m[:17,:17].sum(),fp=m[17,:17].sum())
            rows.append(row)
            if name=='all':
                print(key,*[round(float(row[k]),5) for k in ('ce','brier','geo','miou','vru')])
    return rows


@torch.no_grad()
def main(args):
    torch.set_num_threads(args.threads)
    require(not args.out.exists(),'Use empty report directory')
    start = time.monotonic()
    frames = Frames(args.seed)
    records = {}
    n = len(logit.TESTS)
    cm = np.zeros((n,242,18,18),'i4')
    loss = np.empty((n,242,5),'f8')
    for k in range(4):
        train,hold = x.outer.split(frames.data,frames.folds,k)
        prior = trained.load('center',k,train,hold,device='cpu')
        print('fold',k,len(train),len(hold),flush=True)
        weights,history = fitting(frames,train,prior)
        gc.collect()
        tally,values = assess(frames,hold,prior,weights)
        cm[:,hold],loss[:,hold] = tally,values
        records[k] = dict(train=train,hold=hold,models=history)
        print(k,round(time.monotonic()-start,2),flush=True)
    require(np.isfinite(loss).all() and all(cm[0,k].sum()==r['voxels'] for k,r in enumerate(frames.meta)),
            'Wrong scoring population')
    rows = report(cm,loss,frames.folds)
    args.out.mkdir(parents=True)
    utils.write(args.out/'scores.csv',rows)
    np.savez_compressed(args.out/'counts.npz',cm=cm,loss=loss,arms=logit.TESTS,
                        folds=frames.folds,tokens=frames.data.geometry['tokens'])
    record = dict(folds=records,samples=COUNT,seed=args.seed,seconds=time.monotonic()-start,
                  inputs=inputs(),outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args())
