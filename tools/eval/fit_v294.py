"""Train an image class marginal and conditional depth for every category.

Only the six training scenes have ray targets. Visibility is never passed as
an image feature and the original p does not have to be a surface estimate.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import distance_v294 as model, fit_v290 as base, targets_v283 as occupancy

x,f,bal,digest,require = base.x,base.f,base.bal,base.digest,base.require
ROOT = Path('experiment_reports/v294_fit')
split = base.split


def files():
    paths = [Path(__file__),Path(model.__file__),Path(occupancy.__file__),occupancy.OUT]
    return {**base.files(),**occupancy.files(),**{str(p):digest(p) for p in paths}}


def targets(data,nonempty):
    """Recover exactly the original pairs and add only observed free samples."""
    meta = occupancy.read(data)
    y = torch.full(nonempty.shape,255,dtype=torch.uint8)
    for j,entry in enumerate(meta):
        record = occupancy.load(j,entry)
        site = record['hits'].long()
        y[j].view(-1)[site] = record['label'][record['where'].long()].byte()
    require(torch.equal(y.masked_fill(y==17,255),nonempty.cpu()),'Changed nonempty surfaces')
    require(int((y<18).sum())==12299012,'Incomplete visibility')
    return y


class Samples(base.Samples):
    def __init__(self,device):
        super().__init__(device)
        self.y = targets(self.data,self.y).to(device)


def open_model(kind,fold,train,hold,root=ROOT,device='cuda'):
    item = root/kind/str(fold)
    info = json.loads((item/'record.json').read_text())
    require(info['train']==train and info['hold']==hold and info['kind']==kind and info['fold']==fold
            and info['sources']==files() and info['epochs']==f.EPOCHS
            and info['hash']==digest(item/'weights.npz'),'Different predictor or recording split')
    prior = model.Student(kind)
    with np.load(item/'weights.npz',allow_pickle=False) as payload:
        state = {k:torch.from_numpy(payload[k]) for k in payload.files}
    prior.load_state_dict(state,strict=True)
    return prior.to(device).eval().requires_grad_(False)


def fit(bank,kind,fold,train,hold,root,sources,seed):
    dst = root/kind/str(fold)
    require(not dst.exists(),'Fresh fit required')
    torch.manual_seed(221+seed)
    net = model.Student(kind).to(bank.device)
    total = sum(w.numel() for w in net.parameters())
    require(total==34854,'Unexpected student size')
    target = kind if kind in ('clear','roll') else 'balanced'
    weight,stat = bal.priority(bank.raw,bank.teacher,train,target)
    require(not hold or not weight[hold].count_nonzero(),'Held-out training signals')
    weight = weight.to(bank.device)
    balance = torch.tensor(stat['balance'],device=bank.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005)
    orders = [x.t.train.batches(train,seed,ep) for ep in range(f.EPOCHS)]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    history = []
    for ep,groups in enumerate(orders):
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
        scores = []
        for group in groups:
            batch = bank.batch(group,rng,weight,kind)
            opt.zero_grad(set_to_none=True)
            base,cond = model.objective(net,batch,balance)
            (base+cond).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            scores.append(torch.stack((base.detach(),cond.detach())))
        history.append(torch.stack(scores).mean(0).tolist())
    dst.mkdir(parents=True)
    path = dst/'weights.npz'
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    rec = dict(train=train,hold=hold,kind=kind,fold=fold,seed=seed,loss=history,labels=stat,
               parameters=total,epochs=f.EPOCHS,hash=digest(path),sources=sources,
               sample=f.SAMPLE,teacher=target if kind in ('clear','roll') else 'off',
               batches=sum(map(len,orders)),device=str(bank.device))
    (dst/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    replica = open_model(kind,fold,train,hold,root,bank.device)
    for a,b in zip(replica.parameters(),net.parameters()):
        require(torch.equal(a,b),'Weight serialization')
    return history[-1]


def main(args):
    require(len(set(args.modes))==len(args.modes) and len(set(args.folds))==len(args.folds),'Duplicate fits')
    start = monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = Samples(args.device)
    print('ready',round(monotonic()-start,2),flush=True)
    sources = files()
    for fold in args.folds:
        train,hold = split(bank.data,bank.folds,fold)
        for mode in args.modes:
            loss = fit(bank,mode,fold,train,hold,args.out,sources,args.seed)
            print(mode,fold,*[round(v,4) for v in loss],round(monotonic()-start,2),flush=True)
        gc.collect()
    require(files()==sources,'Changed fitting procedure')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,-1],choices=[0,1,2,3,-1])
    parser.add_argument('--modes',nargs='+',choices=model.MODES,default=list(model.MODES))
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--out',type=Path,default=ROOT)
    main(parser.parse_args())
