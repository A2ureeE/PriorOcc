"""Predict a discrete allocation of eight slots from current camera cues."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import budget_v240 as student, audit_v211

cost = student.teacher
train,f = cost.train,cost.f
t,require,digest = train.t,cost.require,cost.digest
WORK = Path('work_dirs/v240')
OUT = Path('experiment_reports/v240_train')
ARMS = ('prior_agree','geometry_agree','appearance_agree','full_agree','prior_mean','prior_now')
EPOCHS = 6


def load_costs(order):
    root = cost.REPORT
    meta = json.loads((root/'costs.json').read_text())
    require(meta['training_only'] and not meta['smoke'] and meta['positions']==order,
            'Incomplete allocation targets')
    path = cost.ROOT/'opportunity.npy'
    for item in [path,Path(cost.__file__),f.REPORT,train.v.REPORT]:
        require(digest(item)==meta['files'][item.name],'Training tables changed')
    a = np.load(path,mmap_mode='c',allow_pickle=False)
    require(a.shape==(206,4224,7,2) and a.dtype==np.float32,'Bad cost archive')
    return torch.from_numpy(a)


class Bank:
    def __init__(self,smoke=False):
        bank = train.Observations()
        self.order = list(bank.idx)
        self.scenes = [bank.scenes[j] for j in self.order]
        self.folds = bank.rays.folds[self.order]
        self.raw = load_costs(self.order)
        self.features = torch.empty(206,4224,student.CUES,dtype=torch.float16)
        self.recommend = torch.zeros(206,4224,dtype=torch.long)
        proof = json.loads(f.REPORT.read_text())
        for fold in range(4):
            hold = np.flatnonzero(self.folds==fold).tolist()
            if smoke:
                hold = hold[:3]
                prior = f.load(0)
            else:
                tr = np.flatnonzero(bank.rays.folds!=fold).tolist()
                prior,hist = f.train(bank.rays,tr,0)
                np.testing.assert_allclose(hist,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
            for i in hold:
                with torch.no_grad():
                    row = bank.examples([self.order[i]])
                    z,a = prior.rows(row.feature,row.ray)
                    m,b = cost.roles(row.probability,row.keep,z,a.sigmoid())
                    desc = student.describe(*row[:4],z.softmax(1),m,b)
                    self.features[i].copy_(desc)
                    self.recommend[i] = cost.heuristics(m,b,self.raw[i])['inverse'][:,0]-1
            print('Prepared log',fold,len(hold),flush=True)
        if smoke:
            self.keep = [j for j in range(206) if j in np.flatnonzero(self.folds==self.folds[j])[:3]]
        else:
            self.keep = list(range(206))
        for i in self.keep:
            require(torch.isfinite(self.features[i]).all(),'Bad descriptors')

    def sample(self,group,rng):
        index = torch.tensor(group)[:,None]
        cells = torch.tensor(np.stack([rng.choice(4224,1536,replace=False) for _ in group]))
        return self.features[index,cells].flatten(0,1),self.raw[index,cells].flatten(0,1)


def fit(bank,group,arm,seed,smoke):
    torch.manual_seed(240+seed)
    kind,task = arm.split('_')
    net = student.Allocate(kind)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    orders = [t.train.batches(group,seed,ep) for ep in range(1 if smoke else EPOCHS)]
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    hist = []
    for ep,order in enumerate(orders):
        rng = np.random.default_rng(np.random.SeedSequence([240,ep,seed]))
        records = []
        for ids in order:
            x,price = bank.sample(ids,rng)
            opt.zero_grad(set_to_none=True)
            value,total = student.objective(net(x),price,task)
            require(total.item()>0.,'No comparisons')
            (value/total).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            decay.step()
            records.append([float(value.detach()),float(total)])
        a,b = np.sum(records,0)
        hist.append(a/b)
    return net.eval(),hist


@torch.inference_mode()
def evaluate(model,bank,ids,arm,seed):
    rows = []
    for i in ids:
        chosen = model(bank.features[i]).argmax(1)
        price = bank.raw[i]
        v = price[torch.arange(len(chosen)),chosen].sum(0)
        ctrl = price[torch.arange(len(chosen)),bank.recommend[i]].sum(0)
        ref = price[:,6].sum(0)
        totals = torch.bincount(chosen,minlength=7).tolist()
        rows.append(dict(j=bank.order[i],seed=seed,arm=arm,fold=bank.folds[i],scene=bank.scenes[i],
                         current=float(v[0]),future=float(v[1]),inverse_current=float(ctrl[0]),
                         inverse_future=float(ctrl[1]),fixed7_current=float(ref[0]),fixed7_future=float(ref[1]),
                         **{f'k{k+1}':n for k,n in enumerate(totals)}))
    return rows


def summarize(rows):
    result = []
    for arm in dict.fromkeys(x['arm'] for x in rows):
        for seed in sorted({x['seed'] for x in rows}):
            for fold in ['all',0,1,2,3]:
                subset = [r for r in rows if r['arm']==arm and r['seed']==seed and
                          (fold=='all' or r['fold']==fold)]
                vals = {k:np.mean([x[k] for x in subset]) for k in subset[0] if
                        k not in ('arm','seed','fold','j','scene')}
                result.append(dict(arm=arm,seed=seed,fold=fold,n=len(subset),**vals,
                              both=sum(x['current']<0. and x['future']<0. for x in subset)))
    return result


def main(args):
    require(not args.work.exists() and not args.out.exists() and set(args.arms)<=set(ARMS)
            and len(args.arms)==len(set(args.arms)) and set(args.seeds)<={0,1},'Check arms and paths')
    torch.set_num_threads(1)
    start = monotonic()
    bank = Bank(args.smoke)
    args.work.mkdir(parents=True)
    logs,records = [],{}
    for fold in [0,1,2,3,None]:
        group = [i for i in bank.keep if fold is None or bank.folds[i]!=fold]
        test = [i for i in bank.keep if fold is not None and bank.folds[i]==fold]
        for seed in args.seeds:
            for arm in args.arms:
                model,hist = fit(bank,group,arm,seed,args.smoke)
                rows = evaluate(model,bank,test,arm,seed)
                logs.extend(rows)
                name = f'{arm}_{seed}'
                record = dict(fold=fold,loss=hist,n=len(group))
                if fold is None:
                    file = args.work/(name+'.pt')
                    torch.save(model.state_dict(),file)
                    record['checkpoint'] = digest(file)
                records.setdefault(name,[]).append(record)
                print(fold,name,round(hist[-1],5),round(monotonic()-start,2),flush=True)
    summary = summarize(logs)
    args.out.mkdir(parents=True)
    audit_v211.write(args.out/'rows.csv',logs)
    audit_v211.write(args.out/'summary.csv',summary)
    files = [Path(__file__),Path(student.__file__),Path(cost.__file__),f.REPORT,
             cost.REPORT/'costs.json',args.out/'rows.csv',args.out/'summary.csv']
    meta = dict(training_only=True,smoke=args.smoke,sources={p.name:digest(p) for p in files},
                diagnostic='shared teacher and cross-fitted descriptors. Not nested validation.',
                models=records,parameters=sum(p.numel() for p in model.parameters()))
    (args.out/'policy.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for row in summary:
        if row['fold']=='all':
            print(row['arm'],row['seed'],round(row['current'],5),round(row['future'],5),row['both'])


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--smoke',action='store_true')
    a.add_argument('--out',type=Path,default=OUT)
    a.add_argument('--work',type=Path,default=WORK)
    a.add_argument('--arms',nargs='+',default=ARMS)
    a.add_argument('--seeds',type=int,nargs='+',default=[0])
    main(a.parse_args())
