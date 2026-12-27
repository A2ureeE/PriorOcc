"""Fit pre-lift semantics on all six training scenes for the four-scene replay."""
from argparse import ArgumentParser
from pathlib import Path
import time
import json
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v265 as v
require,digest,f,x = v.require,v.digest,v.f,v.x
WORK = Path('work_dirs/v270_prior')
OUT = Path('experiment_reports/v270_prior.json')
MODES = ('center','presence','density','merge','clear','roll')


def inputs():
    files = [Path(m.__file__) for m in (v,v.bal,v.taps,v.taps.taps,v.f,x.t.train,v.warm)]+[
        Path(__file__),v.OUT/'summary.json',v.taps.taps.OUT,v.area.OUT/'checks.json',v.bal.OUT/'summary.json']
    return {str(p):digest(p) for p in files}


def load(name,epoch=6,seed=0,device='cuda',work=WORK,out=OUT):
    report = json.loads(out.read_text())
    require(report['inputs']==inputs() and report['train']==list(range(242)),'Wrong six-scene fit')
    folder = work/(name+str(seed))
    path = folder/f'epoch{epoch}.pt'
    require(report['runs'][name+str(seed)]['weights'][str(epoch)]==digest(path),'Corrupt prior')
    model = f.Prior()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().requires_grad_(False).to(device)


def fit(bank,indices,mode,seed,labels,teacher,folder):
    torch.manual_seed(221+seed)
    prior = f.Prior()
    weights,stats,cost = v.supervision(labels,teacher,indices,mode)
    opt = torch.optim.AdamW(prior.parameters(),lr=.004,weight_decay=.005)
    orders = [x.t.train.batches(indices,seed,ep) for ep in range(f.EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    history,hashes = [],{}
    for ep,groups in enumerate(orders):
        values = []
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
        for group in groups:
            image,d,y,p,q = v.bal.batch(bank,group,weights,rng)
            opt.zero_grad(set_to_none=True)
            loss = v.losses(*prior.rows(image,d),y,p,q,cost)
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
    return dict(losses=history,stats=stats,weights=hashes,seed=seed,teacher=mode in ('clear','roll'))


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Need fresh outputs')
    angular,manifest = v.area.load()
    data,_ = f.labels.open_train()
    require(manifest['train_only'] and manifest['frames']==list(data.geometry['tokens']),'Wrong labels')
    first,_,teacher = v.bal.labels_for_training()
    bank = f.Bank()
    bank.x = v.taps.taps.read('pyramid')
    original = v.bal.targets(bank,first)
    records = {}
    train = list(range(242))
    for mode in MODES:
        start = time.monotonic()
        y = v.targets('center' if mode in ('clear','roll') else mode,original,angular)
        bank.ids = [np.flatnonzero((q.sum(-1)>0).numpy()) for q in y]
        if mode in ('clear','roll'):
            strategy = mode
            supplied = teacher
        else:
            strategy = mode
            supplied = torch.zeros_like(teacher)
        for seed in ((0,1) if mode in ('center','presence') else (0,)):
            label = mode+str(seed)
            folder = args.work/label
            folder.mkdir(parents=True)
            records[label] = fit(bank,train,strategy,seed,y,supplied,folder)
        print(mode,round(time.monotonic()-start,2),flush=True)
    args.out.write_text(json.dumps(dict(inputs=inputs(),train=train,runs=records),
                                   indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
