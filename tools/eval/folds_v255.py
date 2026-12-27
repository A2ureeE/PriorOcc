"""Outer recording splits for the 2D prior, independent of the time head."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import prior_v221 as f

t,require,digest = f.labels.t,f.require,f.digest
ROOT = Path('work_dirs/v255_heads')
REPORT = Path('experiment_reports/v255_front.json')


def split(data,folds,fold):
    if data.name!='train' or len(data.ids)!=242 or len(folds)!=242 or fold not in range(4):
        raise ValueError('Only original training logs are eligible')
    train,valid = [np.flatnonzero(keep).tolist() for keep in (folds!=fold,folds==fold)]
    for positions in (train,valid):
        members = set(positions)
        for j in positions:
            if j in data.anchors:
                require(set(range(j-2,j+5))<=members,'Incomplete history or future')
            if j and data.scenes[j]==data.scenes[j-1]:
                require(j-1 in members,'Truncated scene')
    a,b = ({str(data.scenes[j]) for j in ids} for ids in (train,valid))
    require(a and b and a.isdisjoint(b),'Recording split leaks')
    return train,valid


def grouping(data):
    info = json.loads(f.FOLDS.read_text())['identity']
    require(info['archive']==digest(t.cache.REPORT),'Mismatched camera cache')
    labels = np.array([info['fold'][scene] for scene in data.scenes])
    require(set(labels)==set(range(4)),'Recording coverage')
    return labels


def load(fold,data,train,dev,device='cuda',path=REPORT,work=ROOT):
    meta = json.loads(path.read_text())
    rec = meta['folds'][str(fold)]
    file = work/f'prior{fold}.pt'
    require(meta['train_only'] and meta['code']==digest(Path(__file__)) and
            meta['prior']==digest(Path(f.__file__)) and rec['weights']==digest(file)
            and rec['train']==train and rec['hold']==dev and meta['frames']==list(data.geometry['tokens']),
            'Wrong fit for requested fold')
    net = f.Prior()
    net.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
    return net.requires_grad_(False).to(device).eval()


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.report.exists(),'New fold outputs only')
    bank = f.Bank()
    data,_ = f.labels.open_train()
    folds = grouping(data)
    np.testing.assert_array_equal(folds,bank.folds)
    reference = json.loads(f.REPORT.read_text())
    require(not reference['smoke'] and reference['program']==digest(Path(f.__file__)),'Mismatched reproduction')
    info = dict(frames=list(data.geometry['tokens']),code=digest(Path(__file__)),prior=digest(Path(f.__file__)),
                reference=digest(f.REPORT),folds={},train_only=True)
    args.work.mkdir(parents=True)
    for fold in range(4):
        train,valid = split(data,folds,fold)
        net,losses = f.train(bank,train,0)
        np.testing.assert_allclose(losses,reference['crossfit'][str(fold)]['losses'],atol=1.e-7,rtol=1.e-6)
        path = args.work/f'prior{fold}.pt'
        torch.save(net.state_dict(),path)
        info['folds'][fold] = dict(train=train,hold=valid,losses=losses,weights=digest(path),
                                   logs=sorted({data.scenes[j] for j in valid}))
        print('trained',fold,len(train),len(valid),flush=True)
    args.report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for fold in range(4):
        load(fold,data,*split(data,folds,fold),device='cpu',path=args.report,work=args.work)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--report',type=Path,default=REPORT)
    main(p.parse_args())
