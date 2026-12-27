"""Compare one-class selection with predicting all surfaces in an image cell.

A completed fit holds out one entire log. All interventions use the
same MLP, initial parameters, supervision budget and spatial inputs.
"""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import json
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import footprint_v265 as area, train_v261 as taps
bal,x,f,warm = taps.balance,area.x,area.x.f,taps.balance.warm
require,digest = x.require,x.digest
OUT = Path('experiment_reports/v265')
WORK = Path('work_dirs/v265')
MODES = ('wide','merge','clear','roll','center','density','presence','joint')


def normalize(values):
    total = values.sum(-1,keepdim=True)
    return values/torch.where(total>0.,total,1.)


def targets(mode,original,angular):
    if mode not in MODES or original.shape!=angular.shape or original.shape[-1]!=17:
        raise ValueError('Wrong supervision inputs')
    if mode=='center':
        return original
    if mode=='wide':
        return normalize(angular)
    if mode in ('density','presence'):
        return angular
    if mode=='joint':
        return torch.maximum(angular,original)
    return normalize(original+normalize(angular))


def losses(z,a,y,p,q,weight):

    if weight is None:
        return bal.supervise(z,a,y,p,q)
    original = f.objective(z,a,y,p)
    truth,_ = f.labels.marginals(y,p)
    # Remove the categorical loss and keep the original depth and rank loss.
    common = original+(truth*z.log_softmax(1)).sum()/truth.sum().clamp_min(1.)
    positive = weight*q
    evidence = positive*F.softplus(-z)+(1.-q)*F.softplus(z)
    return common+evidence.sum()/positive.sum().clamp_min(1.)


def supervision(q,teacher,train,mode):
    if mode not in ('presence','joint'):
        loss = mode if mode in ('clear','roll') else 'balanced'
        weights,stats = bal.priority(q,teacher,train,loss)
        return weights,stats,None
    filtered = torch.zeros_like(q)
    filtered[train] = q[train]
    total = filtered.double().sum((0,1))
    sites = (filtered.sum(-1)>0.).sum().double()
    weight = (sites/total.clamp_min(1.)).sqrt().float()
    return filtered,dict(source=total.tolist(),balance=weight.tolist()),weight


def run(bank,train,hold,fold,mode,teacher,first,labels,folder):
    torch.manual_seed(221)
    prior = f.Prior()
    weights,stats,cost = supervision(labels,teacher,train,mode)
    require(not weights[hold].count_nonzero(),'Holdout entered fit')
    opt = torch.optim.AdamW(prior.parameters(),lr=.004,weight_decay=.005)
    orders = [x.t.train.batches(train,0,ep) for ep in range(f.EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    scores,cms,history,hashes = [],[],[],{}
    for ep,groups in enumerate(orders):
        prior.train()
        values = []
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,0]))
        for group in groups:
            image,d,y,p,q = bal.batch(bank,group,weights,rng)
            opt.zero_grad(set_to_none=True)
            loss = losses(*prior.rows(image,d),y,p,q,cost)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(loss.item())
        history.append(float(np.mean(values)))
        if ep+1 in (1,3,6):
            path = folder/f'epoch{ep+1}.pt'
            torch.save(prior.state_dict(),path)
            hashes[ep+1] = digest(path)
            obs,cm = warm.metrics(prior.eval(),bank,hold,first,fold,mode,ep+1)
            scores.extend(obs)
            cms.append(cm)
    return scores,cms,dict(train=train,hold=hold,losses=history,stats=stats,checkpoints=hashes)


def files():
    return [Path(__file__),Path(area.__file__),area.OUT/'checks.json',Path(taps.__file__),
            taps.taps.OUT,Path(taps.taps.__file__)]


def load(mode,fold,train,hold,epoch=6,device='cuda',work=WORK,out=OUT):
    report = json.loads((out/'summary.json').read_text())
    for path in files():
        require(report['inputs'][path.name]==digest(path),'Wrong support model')
    return warm.load(mode,fold,train,hold,epoch,device,work,out)


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Use fresh output')
    angular,manifest = area.load()
    data,_ = f.labels.open_train()
    require(manifest['train_only'] and manifest['frames']==list(data.geometry['tokens']),'Wrong targets')
    first,_,teacher = bal.labels_for_training()
    bank = f.Bank()
    bank.x = taps.taps.read('pyramid')
    original = bal.targets(bank,first)
    records,results,counts = {},[],{}
    for mode in args.modes:
        start = time.monotonic()
        labels = targets(mode,original,angular)
        bank.ids = [np.flatnonzero((q.sum(-1)>0).numpy()) for q in labels]
        require(min(map(len,bank.ids))>=f.SAMPLE,'Not enough labeled positions')
        records[mode] = {}
        cms = []
        for fold in range(4):
            train,hold = x.outer.split(data,bank.folds,fold)
            dest = args.work/mode/str(fold)
            dest.mkdir(parents=True)
            rows,cm,summary = run(bank,train,hold,fold,mode,teacher,first,labels,dest)
            records[mode][fold] = summary
            results.extend(rows)
            cms.append(cm)
        counts[mode] = np.stack(cms)
        print(mode,round(time.monotonic()-start,1),flush=True)
    bal.export(args.out,records,results,counts)
    report = args.out/'summary.json'
    info = json.loads(report.read_text())
    for path in files():
        info['inputs'][path.name] = digest(path)
    report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    main(p.parse_args())
