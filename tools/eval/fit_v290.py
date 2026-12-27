"""Learn one low-dimensional categorical function per ray on four held logs.

Only the three camera coordinates, the original image representation and
depth probabilities are inputs. The labels of a held recording cannot set
the loss balance, the mini-batch sequence, or any weights.
"""
from argparse import ArgumentParser
import gc
import json
import sys
from pathlib import Path
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import category_v290 as model, train_v270 as training

v,x,f = training.v,training.x,training.f
bal,digest,require = v.bal,v.digest,v.require
ROOT = Path('experiment_reports/v290_fit')
N = 4224


def files():
    paths = [Path(m.__file__) for m in (model,f,f.labels,v.taps.taps,bal,bal.warm,x.outer,x.t.train)]
    paths.extend([Path(__file__),v.taps.taps.OUT,bal.ray.OUT/'summary.json',f.labels.REPORT,
                  bal.city.tutor.RECORD,f.FOLDS])
    return {str(p):digest(p) for p in paths}


def split(data,folds,fold):
    if fold==-1:
        return list(range(len(data.ids))),[]
    return x.outer.split(data,folds,fold)


def open_model(kind,fold,train,hold,root=ROOT,device='cuda'):
    item = root/kind/str(fold)
    info = json.loads((item/'record.json').read_text())
    require(info['train']==train and info['hold']==hold and info['kind']==kind and info['fold']==fold
            and info['sources']==files() and info['epochs']==f.EPOCHS
            and info['hash']==digest(item/'weights.npz'),'Different predictor or recording split')
    prior = model.Prior(kind)
    with np.load(item/'weights.npz',allow_pickle=False) as payload:
        state = {k:torch.from_numpy(payload[k]) for k in payload.files}
    prior.load_state_dict(state,strict=True)
    return prior.to(device).eval().requires_grad_(False)


class Samples:
    def __init__(self,device):
        self.device = device
        data,_ = f.labels.open_train()
        self.data,self.folds = data,x.outer.grouping(data)
        bank = f.Bank()
        np.testing.assert_array_equal(self.folds,bank.folds)
        first,_,self.teacher = bal.labels_for_training()
        self.raw = bal.targets(bank,first)
        self.ids = [np.flatnonzero((a.sum(1)>0).numpy()) for a in self.raw]
        require(min(map(len,self.ids))>=f.SAMPLE,'Not enough rays')
        image = v.taps.taps.read('pyramid')
        self.x = image.to(device)
        self.d = bank.d.to(device)
        self.p = bank.p.to(device)
        self.y = bank.y.to(device)
        sensor = torch.from_numpy(data.geometry['lidar'])[:,:,2,3]
        self.z = sensor.repeat_interleave(704,dim=1).float().to(device)
        require(self.z.shape==self.y.shape[:2] and self.x.shape[:3]==(242,6,256),'Unregistered images')

    def batch(self,chosen,rng,weights,kind):
        idx = np.stack([rng.choice(self.ids[j],size=f.SAMPLE,replace=False) for j in chosen])
        rays = torch.from_numpy(idx).to(self.device).reshape(-1)
        frame = torch.as_tensor(chosen,device=self.device).repeat_interleave(f.SAMPLE)
        at = model.columns(rays) if kind=='displaced' else rays
        features = self.x[frame,at//704,:,at%704//44,at%44]
        return (features,self.d[frame,rays],self.z[frame,rays],self.p[frame,rays],
                self.y[frame,rays],weights[frame,rays])


def objective(module,example,balance):
    image,direction,height,p,y,labels = example
    z,coeff,phi = module.field(image,direction,height,p)
    image_loss = -(labels*z.log_softmax(1)).sum()/labels.sum().clamp_min(1.e-12)
    # Geometry and the class query are computed without y. Only the loss
    # is evaluated at the sparse supervised ray-depth pairs.
    exist = y<17
    r,b = torch.where(exist)
    truth = y[r,b].long()
    logits = model.evaluate(z,coeff,phi,r,b)
    weights = p.sqrt()*exist
    amount = weights[r,b]/weights.sum(1)[r].clamp_min(1.e-20)
    costs = amount*balance[truth]
    loss = torch.nn.functional.cross_entropy(logits,truth,reduction='none')
    conditional = (loss*costs).sum()/costs.sum().clamp_min(1.e-12)
    return image_loss,conditional


def fit(bank,kind,fold,train,hold,root,sources,seed):
    dst = root/kind/str(fold)
    require(not dst.exists(),'Fresh fit required')
    torch.manual_seed(221+seed)
    net = model.Prior(kind).to(bank.device)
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
            base,cond = objective(net,batch,balance)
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
