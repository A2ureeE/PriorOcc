"""Learning which surface to emphasize without giving the teacher a class vote.

Class mass is identical with or without the external teacher. A teacher
can only redistribute weight WITHIN each supported class and training log
split. The inference model is the existing 2D head, with no lookup table.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import warm_v256 as warm

f,t,city,ray,logs = warm.f,warm.t,warm.city,warm.ray,warm.logs
require,digest = warm.require,warm.digest
MODES = ('balanced','clear','hard','roll','spatial','disagreement')
OUT = Path('experiment_reports/v258')
ROOT = Path('work_dirs/v258')


def targets(bank,first):
    rows = []
    for j,y in enumerate(bank.y):
        q,_ = f.labels.marginals(y,bank.p[j])
        rows.append(warm.revise(q,torch.zeros_like(q),'nearest',first[j]))
    return torch.stack(rows)


def priority(target,teacher,training,mode):
    if target.shape!=teacher.shape or target.ndim!=3 or target.size(-1)!=17 or mode not in MODES:
        raise ValueError('Mismatched teacher or targets')
    if not training or len(set(training))!=len(training):
        raise ValueError('Use a set of training frames')
    # Compute all statistics on the training subset, never the held-out log.
    q = target[training].double()
    t = teacher[training].double()
    if mode=='roll':
        t = t.view(-1,6,16,44,17).roll(22,3).reshape_as(t)
    original = q.sum((0,1))
    weight = original.clamp_min(1.).rsqrt()
    scaled = q*weight
    reference = scaled.sum((0,1))
    center = (q*t).sum((0,1))/original.clamp_min(1.e-30)
    sign = 0. if mode=='balanced' else -1. if mode in ('hard','disagreement') else 1.
    new = scaled*(1.+sign*(t-center))
    error = (reference-new.sum((0,1))).abs().max().item()
    require(error<1.e-7 and new.min()>=-1.e-12 and not new[q==0].count_nonzero(),'Teacher changed class support')
    # Restore unit mean over supported rays. Held-out labels cannot reach fit.
    train_rows = torch.zeros_like(target)
    train_rows[training] = (new*(original.sum()/reference.sum())).float()
    return train_rows,dict(source=original.tolist(),balance=weight.tolist(),center=center.tolist(),error=error)


def batch(bank,chosen,weights,rng):
    chunks = []
    for j in chosen:
        u = torch.from_numpy(rng.choice(bank.ids[j],size=f.SAMPLE,replace=False))
        chunks.append((f.values(bank.x[j],u),bank.d[j,u],bank.y[j,u],bank.p[j,u],weights[j,u]))
    return tuple(torch.cat(v) for v in zip(*chunks))


def supervise(z,a,y,p,target):
    q,_ = f.labels.marginals(y,p)
    norm = target.sum().clamp_min(1.e-12)
    replace = q/q.sum().clamp_min(1.)-target/norm
    return f.objective(z,a,y,p)+(replace*z.log_softmax(1)).sum()


def run(bank,train,hold,fold,mode,teacher,first,labels,folder,seed=0):
    torch.manual_seed(221+seed)
    prior = f.Prior()
    weights,stats = priority(labels,teacher,train,mode)
    require(not weights[hold].count_nonzero(),'Holdout supervision leaked')
    opt = torch.optim.AdamW(prior.parameters(),lr=.004,weight_decay=.005)
    orders = [t.train.batches(train,seed,ep) for ep in range(f.EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    scores,cms,losses,hashes = [],[],[],{}
    for ep,groups in enumerate(orders):
        prior.train()
        values = []
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
        for group in groups:
            x,d,y,p,target = batch(bank,group,weights,rng)
            opt.zero_grad(set_to_none=True)
            loss = supervise(*prior.rows(x,d),y,p,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(loss.item())
        losses.append(float(np.mean(values)))
        if ep+1 in (1,3,6):
            path = folder/f'epoch{ep+1}.pt'
            torch.save(prior.state_dict(),path)
            hashes[ep+1] = digest(path)
            if hold:
                data,cm = warm.metrics(prior.eval(),bank,hold,first,fold,mode,ep+1)
                scores.extend(data)
                cms.append(cm)
    return scores,cms,dict(train=train,hold=hold,losses=losses,stats=stats,checkpoints=hashes)


def labels_for_training():
    raw = ray.WORK/'render.pt'
    require(json.loads((ray.OUT/'summary.json').read_text())['inputs']['render.pt']==digest(raw),'Changed rays')
    pieces = torch.load(raw,map_location='cpu',weights_only=True)
    return pieces['y'],pieces['spatial'],city.mapped(city.tutor.load())[:,:,:17].contiguous()


def export(out,records,results,counts):
    out.mkdir(parents=True)
    warm.audit.write(out/'log.csv',results)
    np.savez_compressed(out/'ray_confusions.npz',**counts)
    overall = []
    for mode,by_fold in counts.items():
        for epoch,cm in zip((1,3,6),by_fold.sum(0)):
            tp = cm.diagonal()
            iou = tp/np.maximum(cm.sum(1)+cm.sum(0)-tp,1)
            vru = [2,6,7]
            use = [r for r in results if r['epoch']==epoch and r['model']==mode and r['scope']=='all']
            total = sum(r['n'] for r in use)
            require(cm.sum()==total==842456,'Different ray populations')
            overall.append(dict(model=mode,epoch=epoch,n=total,acc=tp.sum()/total,miou=iou.mean(),
                                nll=sum(r['n']*r['nll'] for r in use)/total,
                                vru_acc=tp[vru].sum()/cm[vru].sum(),vru_iou=iou[vru].mean(),
                                road_iou=iou[11:15].mean(),ped_iou=iou[7],car_iou=iou[4]))
    warm.audit.write(out/'overall.csv',overall)
    files = [Path(x.__file__) for x in (warm,city,logs,f)]+[Path(__file__),logs.REPORT,city.tutor.RECORD,
                                                           ray.OUT/'summary.json']
    summary = dict(folds=records,training_only=True,inputs={p.name:digest(p) for p in files},
                   outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Fresh training only')
    first,spatial,teacher = labels_for_training()
    data,_ = f.labels.open_train()
    bank = f.Bank()
    labels = targets(bank,first)
    records,results,counts = {},[],{}
    for name in args.modes:
        start = time.monotonic()
        source = spatial if name in ('spatial','disagreement') else teacher
        records[name] = {}
        arr = []
        for fold in range(4):
            train,hold = logs.split(data,bank.folds,fold)
            dest = args.work/name/str(fold)
            dest.mkdir(parents=True)
            rows,cms,summary = run(bank,train,hold,fold,name,source,first,labels,dest)
            records[name][fold] = summary
            results.extend(rows)
            arr.append(cms)
        counts[name] = np.stack(arr)
        print(name,round(time.monotonic()-start,1),flush=True)
    export(args.out,records,results,counts)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    main(p.parse_args())
