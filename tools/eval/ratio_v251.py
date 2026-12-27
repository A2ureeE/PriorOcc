"""Can image evidence change an already rendered belief without counting location twice?"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v249 as base

f,o,digest,require = base.f,base.o,base.digest,base.require
OUT = Path('experiment_reports/v251_train')
WORK = Path('work_dirs/v251')
MODES = ('spatial','first','product','soft','global','row','position','weak','reverse','roll','uniform')


def average(q,mode):
    if q.shape!=(4224,17):
        raise ValueError('Expected six camera class tables')
    if mode=='global':
        return q.mean(0,keepdim=True).expand_as(q)
    if mode=='row':
        return q.reshape(6,16,44,17).mean(2,keepdim=True).expand(-1,-1,44,-1).reshape(-1,17)
    return q


def tilt(spatial,q,control,mode):
    if mode not in MODES or spatial.shape!=q.shape or q.shape!=control.shape:
        raise ValueError('Unmatched image and spatial hypotheses')
    if mode=='spatial':
        return spatial
    if mode=='first':
        return q
    if mode=='product':
        p = spatial*q
    elif mode=='soft':
        p = (spatial*q).sqrt()
    else:
        value = q.clamp_min(1.e-12)/control.clamp_min(1.e-12)
        if mode=='reverse':
            value = 1./value
        elif mode=='weak':
            value = value.sqrt()
        elif mode=='uniform':
            value = 1./control.clamp_min(1.e-12)
        p = spatial*value
    return p/p.sum(-1,keepdim=True).clamp_min(1.e-20)


@torch.no_grad()
def predict(net,bank,ids):
    q = [net.rows(o.flatten(bank.x[j]),bank.d[j])[0].softmax(1) for j in ids]
    return torch.stack(q)


def main(args):
    torch.set_num_threads(2)
    require(not args.out.exists() and not args.work.exists(),'Fresh fold audit only')
    data,pack = f.labels.open_train()
    bank = f.Bank()
    y,r,source = base.collect(args.source,data,pack,bank)
    prev = json.loads((base.ROOT/'first.json').read_text())
    require(source==prev['source'],'Different spatial model')
    args.work.mkdir(parents=True)
    torch.save(dict(y=y,spatial=r),args.work/'render.pt')
    obs = base.Bank(bank,y)
    torch.set_num_threads(1)
    rows = []
    held = torch.zeros_like(r)
    reference = torch.zeros((4,4224,17))
    for fold in range(4):
        tr,dev = (np.flatnonzero(g).tolist() for g in (bank.folds!=fold,bank.folds==fold))
        net,loss = obs.train(tr,0)
        np.testing.assert_allclose(loss,prev['folds'][str(fold)]['losses'],atol=1.e-7,rtol=1.e-6)
        pi = predict(net,bank,tr).mean(0)
        reference[fold] = pi
        target = predict(net,bank,dev)
        held[dev] = target
        mask = y[dev]>=0
        label = y[dev][mask]
        spatial = r[dev][mask]
        for mode in MODES:
            a = target
            b = average(pi,mode)
            if mode=='roll':
                a = a.reshape(-1,6,16,44,17).roll(22,3).reshape_as(a)
                b = b.view(6,16,44,17).roll(22,2).reshape_as(b)
            out = tilt(spatial,a[mask],b.expand_as(a)[mask],mode)
            rows += list(base.records(out,label,mode,fold))
        print('fold',fold,flush=True)
    torch.save(dict(prior=held,control=reference,fold=torch.from_numpy(bank.folds)),args.work/'held.pt')
    pi = torch.stack([predict(base.load(seed,'cpu'),bank,list(range(len(y)))).mean(0) for seed in (0,1)])
    torch.save(pi,args.work/'position.pt')
    args.out.mkdir(parents=True)
    base.audit_v211.write(args.out/'folds.csv',rows)
    files = [Path(__file__),Path(base.__file__),base.ROOT/'first.json',args.out/'folds.csv',
             args.work/'render.pt',args.work/'held.pt',args.work/'position.pt']
    inputs = {p.name:digest(p) for p in files}
    (args.out/'summary.json').write_text(json.dumps(dict(frames=len(y),source=source,training_only=True,
                    inputs=inputs),indent=2,allow_nan=False)+'\n')


def load(seed,device='cuda'):
    meta = json.loads((OUT/'summary.json').read_text())
    for file in [Path(__file__),base.ROOT/'first.json',WORK/'position.pt']:
        require(meta['inputs'][file.name]==digest(file) and meta['frames']==242 and meta['training_only'],
                'Wrong normalization data')
    return torch.load(WORK/'position.pt',map_location='cpu',weights_only=True)[seed].to(device)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
