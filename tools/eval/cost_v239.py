"""Training-only value of giving a depth integration slot to one role.

The number of slots is fixed at eight. Compute all seven nonempty
allocations on each ray without rerunning the spatial or forecast model
for each choice. Two costs correspond to current and future losses.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v234 as train, inverse_v237 as old, audit_v211

r,f,o = old.r,train.f,old.r.o
digest,require = train.digest,train.require
ROOT = Path('work_dirs/v239')
REPORT = Path('experiment_reports/v239_targets')
BUDGET = 8


def roles(p,keep,z,a):
    allocation = o.assign(p,keep,a,z)
    mobile = allocation.mobile.clamp_min(0.).minimum(allocation.mass)
    return mobile,allocation.mass-mobile


def budget(m,b,share):
    if share.shape!=(len(m),1) or share.dtype!=torch.long:
        raise ValueError('Expect one integer assignment per ray')
    a = r.integrate(m,share,BUDGET)
    return a+r.integrate(b,BUDGET-share,BUDGET)


def table(m,b,g0,gf):
    costs = []
    g = torch.stack([g0,gf],1)
    for k in range(1,BUDGET):
        slots = torch.full((len(m),1),k,dtype=torch.long,device=m.device)
        change = budget(m,b,slots)-(m+b)
        costs.append((change[:,None]*g).sum(-1))
    return torch.stack(costs,1)


def heuristics(m,b,cost):
    first = torch.ones(len(m),1,device=m.device,dtype=torch.long)
    direct = r.count_by_spread(m,b,BUDGET).clamp(1,BUDGET-1)
    average = cost.mean(-1)
    base = cost[:,3:4,:]
    # Oracle one-step choice with and without a per-ray Pareto veto
    # versus equal slots. These must never be used at deployment.
    agreement = (cost<=base).all(-1)
    constrained = average.masked_fill(~agreement,torch.inf).argmin(1,keepdim=True)
    return {**{f'fixed{k}':first*k for k in range(1,BUDGET)},'spread':direct,
            'inverse':BUDGET-direct,'oracle':1+average.argmin(1,keepdim=True),
            'veto':1+constrained,'worst':1+average.argmax(1,keepdim=True)}


def analyze(obs,prior,verify=False):
    z,a = prior.rows(obs.feature,obs.ray)
    a = a.sigmoid()
    m,b = roles(obs.probability,obs.keep,z,a)
    cost = table(m,b,obs.current,obs.future)
    require(torch.isfinite(cost).all(),'Nonfinite marginal cost')
    choices = heuristics(m,b,cost)
    rows = []
    for name,slots in choices.items():
        contribution = cost.gather(1,(slots-1)[:,:,None].expand(-1,-1,2))[:,0]
        if verify and name in ('inverse','spread','fixed4','veto'):
            dense = budget(m,b,slots)
            if name!='veto':
                style = {'inverse':'inverse','spread':'spread','fixed4':'balanced'}[name]
                plan = o.assign(obs.probability,obs.keep,a,z)
                # Empty groups do not consume budget in the original
                # non-balanced rules. Check on the common support.
                active = (m.sum(1)>0)&(b.sum(1)>0)
                ref = r.coarsen(plan,BUDGET,style).mass
                torch.testing.assert_close(dense[active],ref[active],atol=1.e-6,rtol=1.e-5)
            diff = dense-(m+b)
            torch.testing.assert_close(contribution,torch.stack([(diff*h).sum(1) for h in
                                       (obs.current,obs.future)],1),atol=1.e-8,rtol=1.e-5)
            if name=='veto':
                require((contribution<=cost[:,3]+1.e-9).all(),'Veto violated')
        rows.append(dict(strategy=name,current=float(contribution[:,0].sum()),
                         future=float(contribution[:,1].sum()),slots=float(slots.float().mean()),
                         n_better_both=int((contribution<cost[:,3]).all(-1).sum()),
                         n_worse_both=int((contribution>cost[:,3]).all(-1).sum())))
    return rows,cost


def main(args):
    require(not args.out.exists() and not args.work.exists(),'Fresh training archive required')
    torch.set_num_threads(1)
    bank = train.Observations()
    args.work.mkdir(parents=True)
    path = args.work/'opportunity.npy'
    proof = json.loads(f.REPORT.read_text())
    entries = list(bank.idx)
    selected = entries[:2] if args.smoke else entries
    dst = np.lib.format.open_memmap(path,'w+',dtype=np.float32,shape=(len(selected),4224,7,2))
    all_rows,seen = [],set()
    for fold in range(4):
        hold = [j for j in selected if bank.rays.folds[j]==fold]
        if not hold:
            continue
        if args.smoke:
            prior = f.load(0)
        else:
            indices = np.flatnonzero(bank.rays.folds!=fold).tolist()
            prior,loss = f.train(bank.rays,indices,0)
            np.testing.assert_allclose(loss,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        with torch.no_grad():
            for number,j in enumerate(hold):
                rows,cost = analyze(bank.examples([j]),prior,number==0)
                dst[selected.index(j)] = cost.numpy()
                all_rows.extend(dict(j=j,fold=fold,scene=bank.scenes[j],**x) for x in rows)
                seen.add(j)
        print('Covered',fold,len(seen),flush=True)
    require(sorted(seen)==selected,'Incomplete allocation bank')
    dst.flush()
    args.out.mkdir(parents=True)
    aggregate = []
    for fold in ['all',*sorted(set(x['fold'] for x in all_rows))]:
        for name in dict.fromkeys(x['strategy'] for x in all_rows):
            group = [x for x in all_rows if x['strategy']==name and (fold=='all' or x['fold']==fold)]
            row = dict(strategy=name,fold=fold,n=len(group))
            for key in ('current','future','slots','n_better_both','n_worse_both'):
                row[key] = np.mean([x[key] for x in group])
            row['both'] = sum(x['current']<0 and x['future']<0 for x in group)
            if fold=='all':
                print(name,round(row['current'],6),round(row['future'],6),row['both'])
            aggregate.append(row)
    audit_v211.write(args.out/'frames.csv',all_rows)
    audit_v211.write(args.out/'means.csv',aggregate)
    files = [Path(__file__),Path(r.__file__),Path(o.__file__),Path(train.__file__),train.v.REPORT,
             f.REPORT,path,args.out/'frames.csv',args.out/'means.csv']
    record = dict(training_only=True,smoke=args.smoke,uses_future_loss=True,
                  folds='front prior held by log, task readout seen all train',positions=selected,
                  files={p.name:digest(p) for p in files})
    (args.out/'costs.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--work',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=REPORT)
    main(parser.parse_args())
