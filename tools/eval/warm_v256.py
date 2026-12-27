"""Train-only semantic warm start with untouched 3D class and order supervision.

Compare the first, middle and final epochs at the same number of updates.
Teacher probabilities are consumed only on the training side of each log
split. No prediction reads a position table, image teacher or previous log.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import folds_v255 as logs, align_v253 as city, ratio_v251 as ray, audit_v211 as audit

f,t,require,digest = logs.f,logs.t,logs.require,logs.digest
MODES = ('self','direct','supported','shift','nearest')
ROOT = Path('work_dirs/v256')
OUT = Path('experiment_reports/v256')


def revise(q,external,mode,first):
    """Keep one target per ray. The teacher cannot create a missing class
    in supported/shift mode. It can only spend its *compatible* confidence.
    Leftover or unmapped probability returns to the unmodified 3D target.
    """
    if q.shape!=external.shape or q.shape[-1]!=17 or mode not in MODES or first.shape!=q.shape[:-1]:
        raise ValueError('Expected 17 classes, a teacher and a surface label at each location')
    if mode=='self':
        return q
    if mode=='nearest':
        external = torch.nn.functional.one_hot(first.clamp_min(0).long(),17).float()*(first>=0)[...,None]
    if mode in ('supported','shift'):
        external = external*(q>0)
    mass = external.sum(-1,keepdim=True).clamp(0.,1.)
    return q+.5*(external-mass*q)


def loss(z,a,y,p,teacher,mode,first):
    base = f.objective(z,a,y,p)
    if mode=='self':
        return base
    q,_ = f.labels.marginals(y,p)
    adjusted = revise(q,teacher,mode,first)
    # Replace only the input to the original 17-way loss. Keep the
    # temporal, foreground ranking and weighting conventions unchanged.
    adjustment = ((q-adjusted)*z.log_softmax(1)).sum()/q.sum().clamp_min(1.)
    return base+adjustment


def targets(bank,ids,mode,teacher,first,rng):
    chunks = []
    for j in ids:
        u = torch.from_numpy(rng.choice(bank.ids[j],size=f.SAMPLE,replace=False))
        chunks.append((f.values(bank.x[j],u),bank.d[j,u],bank.y[j,u],bank.p[j,u],teacher[j,u],first[j,u]))
    return tuple(torch.cat(v) for v in zip(*chunks))


@torch.no_grad()
def metrics(net,bank,ids,teacher_free,fold,mode,epoch):
    pred = torch.stack([net.rows(f.o.flatten(bank.x[j]),bank.d[j])[0].softmax(1) for j in ids])
    target = teacher_free[ids]
    use = target>=0
    p,y = pred[use],target[use]
    cm = torch.bincount(y*17+p.argmax(1),minlength=289).view(17,17)
    vru = [2,6,7]
    top = cm.diag()
    union = cm.sum(0)+cm.sum(1)-top
    rows = []
    records = list(ray.base.records(p,y,mode,fold))
    for scope,categories in [('all',list(range(17))),('vru',vru),('road',list(range(11,15))),
                             ('motor',[4,10,9,3,5])]:
        rec = next((v for v in records if v['scope']==scope),None)
        if rec:
            rows.append(dict(epoch=epoch,**rec,miou=float((top/union.clamp_min(1))[categories].mean())))
    return rows,cm.numpy()


def run(bank,train,hold,fold,mode,teacher,first,folder):
    torch.manual_seed(221)
    net = f.Prior()
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005)
    orders = [t.train.batches(train,0,ep) for ep in range(f.EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    if mode=='shift':
        teacher = teacher.reshape(-1,6,16,44,17).roll(22,3).reshape(-1,4224,17)
    rows,cms,losses,checkpoints = [],[],[],{}
    for ep,batches in enumerate(orders):
        net.train()
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,0]))
        vals = []
        for ids in batches:
            x,d,y,p,tgt,surface = targets(bank,ids,mode,teacher,first,rng)
            opt.zero_grad(set_to_none=True)
            error = loss(*net.rows(x,d),y,p,tgt,mode,surface)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            vals.append(error.item())
        losses.append(float(np.mean(vals)))
        if ep+1 in (1,3,6):
            net.eval()
            path = folder/f'epoch{ep+1}.pt'
            torch.save(net.state_dict(),path)
            checkpoints[ep+1] = digest(path)
            block,cm = metrics(net,bank,hold,first,fold,mode,ep+1)
            rows.extend(block)
            cms.append(cm)
    if mode=='self':
        ref = json.loads(logs.REPORT.read_text())
        np.testing.assert_allclose(losses,ref['folds'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-7)
    return rows,np.stack(cms),dict(losses=losses,checkpoints=checkpoints,train=train,hold=hold)


def load(mode,fold,train,hold,epoch=6,device='cuda',work=ROOT,out=OUT):
    report = json.loads((out/'summary.json').read_text())
    rec = report['folds'][mode][str(fold)]
    path = work/mode/str(fold)/f'epoch{epoch}.pt'
    require(rec['checkpoints'][str(epoch)]==digest(path) and rec['train']==train and rec['hold']==hold
            and report['inputs']['warm_v256.py']==digest(Path(__file__)),'Mismatched prior or split')
    net = f.Prior()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.requires_grad_(False).eval().to(device)


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Use a fresh folder')
    raw = ray.WORK/'render.pt'
    require(json.loads((ray.OUT/'summary.json').read_text())['inputs']['render.pt']==digest(raw),'Different targets')
    first = torch.load(raw,map_location='cpu',weights_only=True)['y']
    data,_ = f.labels.open_train()
    bank = f.Bank()
    teacher = city.mapped(city.tutor.load())[:,:,:17].contiguous()
    require(teacher.shape[:2]==first.shape==(242,4224),'Changed rays')
    files = [Path(m.__file__) for m in (logs,city,f,ray)]+[Path(__file__),logs.REPORT,city.tutor.RECORD,raw]
    inputs = {p.name:digest(p) for p in files}
    records,results = {},[]
    counts = {}
    for mode in args.modes:
        start = time.monotonic()
        records[mode] = {}
        arr = []
        for fold in range(4):
            train,hold = logs.split(data,bank.folds,fold)
            dest = args.work/mode/str(fold)
            dest.mkdir(parents=True)
            rows,cms,rec = run(bank,train,hold,fold,mode,teacher,first,dest)
            results.extend(rows)
            records[mode][fold] = rec
            arr.append(cms)
        counts[mode] = np.stack(arr)
        print(mode,round(time.monotonic()-start,2),flush=True)
    args.out.mkdir(parents=True)
    audit.write(args.out/'log.csv',results)
    np.savez_compressed(args.out/'ray_confusions.npz',**counts)
    rows = []
    for mode,by_fold in counts.items():
        for epoch,cm in zip((1,3,6),by_fold.sum(0)):
            tp = cm.diagonal()
            iou = tp/np.maximum(cm.sum(1)+cm.sum(0)-tp,1)
            vru = [2,6,7]
            use = [r for r in results if r['epoch']==epoch and r['model']==mode and r['scope']=='all']
            total = sum(r['n'] for r in use)
            require(cm.sum()==total==842456,'Mismatched rays')
            rows.append(dict(model=mode,epoch=epoch,n=total,acc=tp.sum()/total,miou=iou.mean(),
                             nll=sum(r['n']*r['nll'] for r in use)/total,
                             vru_acc=tp[vru].sum()/cm[vru].sum(),vru_iou=iou[vru].mean(),
                             road_iou=iou[11:15].mean(),ped_iou=iou[7],car_iou=iou[4]))
    audit.write(args.out/'overall.csv',rows)
    summary = dict(inputs=inputs,folds=records,training_only=True,
                   outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    main(p.parse_args())
