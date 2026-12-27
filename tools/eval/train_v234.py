"""Train a causal student on current and forecast costs, using training logs only."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from typing import NamedTuple
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import priority_v234 as student, replay_v233 as replay, audit_v211

d,o,v = student.d,student.o,replay.v
t,f = v.t,v.lift.f
require,digest = v.require,v.digest
SAMPLE,EPOCHS = 1536,6
OBJECTIVES = ('common','mean','now','future')
ARMS = ('semantic_common','flat_common','visual_common','position_common',
        'semantic_mean','semantic_now','semantic_future')
WORK = Path('work_dirs/v234')


class Example(NamedTuple):
    feature: torch.Tensor
    ray: torch.Tensor
    altitude: torch.Tensor
    probability: torch.Tensor
    keep: torch.Tensor
    current: torch.Tensor
    future: torch.Tensor


class Observations:
    def __init__(self):
        train,_ = f.labels.open_train()
        self.rays = f.Bank()
        self.values,self.idx,info = replay.archive(train)
        self.scenes = train.scenes
        self.height = torch.from_numpy(train.geometry['lidar'])[:,:,2,3].contiguous()
        require(info['temporal']==v.ref.heads()[1],'Training temporal head drifted')
        require(self.height.shape==(len(train.scenes),6),'Camera origin required')
        # The deposited mask is label-independent. Use the actual grid
        # dimensions (including the FP32 upper edge), never gt visibility.
        for j in list(self.idx)[:2]:
            x,k,e = v.c.frame(train,j,'cpu')
            xyz = t.space.frustum(k,e)
            locations = t.space.locations(xyz,keep=v.lift.physical(xyz))
            actual = torch.zeros_like(xyz[...,0].flatten(),dtype=torch.bool).scatter_(0,locations.depth,True)
            require(torch.equal(o.flatten(actual.reshape(*xyz.shape[:-1])),self.rays.valid[j]),'Ray support mismatch')

    def examples(self,ids,rng=None):
        b = self.rays
        batch = []
        for j in ids:
            which = torch.arange(4224) if rng is None else torch.from_numpy(rng.choice(4224,SAMPLE,replace=False))
            pair = self.values[self.idx[j]]
            batch.append((f.values(b.x[j],which),b.d[j,which],self.height[j,which//704,None],
                           b.p[j,which],b.valid[j,which],pair[0,which],pair[1,which]))
        return Example(*(torch.cat(w) for w in zip(*batch)))


def parts(data,prior,kind):
    with torch.no_grad():
        if kind in ('semantic','flat'):
            z,a = prior.rows(data.feature,data.ray)
            quality = a.sigmoid()
        else:
            z = data.probability.new_zeros(len(data.feature),17)
            quality = torch.zeros_like(data.probability)
        roles = student.assign(data.probability,data.keep,quality,z,kind)
        return roles,z.softmax(1),quality


def objective(data,prior,model,arm):
    kind,mode = arm.split('_')
    roles,q,a = parts(data,prior,kind)
    target = d.teacher(roles,data.current,data.future,mode)
    cost = target.alpha*data.current+(1.-target.alpha)*data.future
    pred = model(*data[:4],q,a,kind)
    loss,energy = student.precision_cost(roles,pred,target.priority,cost)
    return loss,energy,roles,target,pred


def fit(bank,prior,ids,arm,seed,smoke=False):
    torch.manual_seed(234+seed)
    model = student.Priority()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
    schedule = [t.train.batches(ids,seed,ep) for ep in range(1 if smoke else EPOCHS)]
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,schedule)))
    history = []
    for ep,batches in enumerate(schedule):
        rng = np.random.default_rng(np.random.SeedSequence([234,ep,seed]))
        stats = []
        for group in batches:
            obs = bank.examples(group,rng)
            opt.zero_grad(set_to_none=True)
            loss,energy,*_ = objective(obs,prior,model,arm)
            require(energy.item()>0.,'No counterfactual signal')
            (loss/energy).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            decay.step()
            stats.append([loss.item(),energy.item()])
        a,b = np.sum(stats,0)
        history.append(a/b)
    return model.eval(),history


@torch.no_grad()
def check(bank,prior,model,js,fold,arm,seed):
    rows = []
    for j in js:
        data = bank.examples([j])
        loss,norm,roles,target,pred = objective(data,prior,model,arm)
        delta = d.metric(roles,pred)
        changed = roles.total+delta
        require(changed.min()>-1.e-6 and delta.sum(1).abs().max()<1.e-6
                and (delta[~data.keep]==0.).all(),'Nonconservative student')
        first = (delta*data.current).sum()
        later = (delta*data.future).sum()
        ideal0,idealf = target.change_now.sum(),target.change_future.sum()
        rows.append(dict(fold=fold,arm=arm,seed=seed,scene=bank.scenes[j],j=j,
                         current=float(first),future=float(later),ref_current=float(ideal0),
                         ref_future=float(idealf),loss=float(loss),normalizer=float(norm),
                         fraction=float(.5*delta.abs().sum()/roles.total.sum())))
    return rows


def summary(rows):
    result = []
    for arm in dict.fromkeys(r['arm'] for r in rows):
        for seed in sorted(set(r['seed'] for r in rows)):
            group = [r for r in rows if r['arm']==arm and r['seed']==seed]
            for fold in ['all',*sorted(set(r['fold'] for r in group))]:
                batch = [r for r in group if fold=='all' or r['fold']==fold]
                stats = {k:np.mean([r[k] for r in batch]) for k in
                         ('current','future','ref_current','ref_future','loss','normalizer','fraction')}
                result.append(dict(arm=arm,seed=seed,fold=fold,n=len(batch),
                                   both=sum(r['current']<0 and r['future']<0 for r in batch),
                                   ratio=stats['loss']/stats['normalizer'],**stats))
    return result


def main(args):
    require(not args.out.exists() and not args.work.exists(),'Use fresh directories')
    require(set(args.arms)<=set(ARMS) and len(args.arms)==len(set(args.arms))
            and set(args.seeds)<={0,1} and len(set(args.seeds))==len(args.seeds),'Bad arms or seeds')
    torch.set_num_threads(1)
    args.work.mkdir(parents=True)
    bank = Observations()
    start = monotonic()
    rows,records = [],{}
    proof = json.loads(f.REPORT.read_text())
    kind = 'full' if args.full else 'folds'
    for fold in ([None] if args.full else range(1 if args.smoke else 4)):
        tr = [j for j in bank.idx if fold is None or bank.rays.folds[j]!=fold]
        test = [] if fold is None else [j for j in bank.idx if bank.rays.folds[j]==fold]
        if fold is not None:
            require(not {bank.scenes[j] for j in tr}.intersection(bank.scenes[j] for j in test),'Overlap')
        if args.smoke:
            tr = tr[:8]
            test = test[:2]
        if args.full:
            prior = f.load(0)
        elif args.smoke:
            prior,_ = f.train(bank.rays,tr,0,1)
        else:
            prior,losses = f.train(bank.rays,np.flatnonzero(bank.rays.folds!=fold).tolist(),0)
            np.testing.assert_allclose(losses,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        for seed in args.seeds:
            for arm in args.arms:
                model,hist = fit(bank,prior,tr,arm,seed,args.smoke)
                label = arm+'_'+str(seed)
                log = check(bank,prior,model,test,fold,arm,seed)
                rows.extend(log)
                rec = dict(fold=fold,loss=hist,train=len(tr),held=len(test))
                if args.full:
                    path = args.work/(label+'.pt')
                    torch.save(model.state_dict(),path)
                    rec['checkpoint'] = digest(path)
                records.setdefault(label,[]).append(rec)
                print(kind,fold,label,round(monotonic()-start,1),round(hist[-1],4),
                      [[round(r['current'],6),round(r['future'],6),r['both']] for r in summary(log)[:1]],
                      flush=True)
    args.out.mkdir(parents=True)
    files = [Path(src.__file__) for src in (student,d,o,replay,v,f)]
    files += [Path(__file__),f.REPORT,v.REPORT]
    if rows:
        if not args.smoke:
            for arm in args.arms:
                for seed in args.seeds:
                    require(sorted(r['j'] for r in rows if r['arm']==arm and r['seed']==seed)==list(bank.idx),
                            'Missing held-out training ray')
        files.extend([args.out/'rows.csv',args.out/'summary.csv'])
        audit_v211.write(files[-2],rows)
        audit_v211.write(files[-1],summary(rows))
    metadata = dict(smoke=args.smoke,training_only=True,mode=kind,epochs=1 if args.smoke else EPOCHS,
                    sample=SAMPLE,temporal_seen_all_training=True,models=records,
                    sources={p.name:digest(p) for p in files},parameter_count=sum(p.numel() for p in model.parameters()))
    (args.out/'student.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--arms',nargs='+',default=['semantic_common','visual_common','semantic_mean'])
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--full',action='store_true')
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
