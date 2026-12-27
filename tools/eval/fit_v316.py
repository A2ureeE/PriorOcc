"""Test a joint overlap population across training clips, at fixed readout size."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as ref, fit_v315 as previous, overlap_v316 as law

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
step_one,research = previous.step_one,previous.research
engine,require,digest = ref.engine,ref.require,ref.digest
field,setup,stamps = ref.field,ref.setup,ref.stamps
EPOCHS,COUNT = ref.EPOCHS,ref.COUNT
ARMS = ('batch_refit','batch_raw_refit',*(mode+'_'+obs for mode in ('union','pooled')
                                         for obs in ('refit','raw_refit','class_mass','image')))
ROOT = Path('experiment_reports/v316_fit')


def files():
    paths = [Path(v.__file__) for v in (previous,law)]
    return {**previous.files(),**{str(p):digest(p) for p in [*paths,Path(__file__)]}}


def build(net,images,data,gt,train,hold,fold,smoke,arms):
    tags = tuple(dict.fromkeys(a.split('_',1)[1] for a in arms))
    return previous.build(net,images,data,gt,train,hold,fold,smoke,tags)


def fit_arm(arm,bank,seed,smoke):
    mode,tag = arm.split('_',1)
    votes = bank[tag].cuda()
    labels = bank['labels'].cuda()
    obj = t.fp.PathHead('flux')
    obj.occupancy = t.fp.PathHead('dual')
    obj.cuda()
    overlap = law.Overlap(len(labels),mode)
    params = list(obj.parameters())
    opt = torch.optim.AdamW(params,lr=.025,weight_decay=1.e-4,fused=True)
    rounds = [t.train.batches(list(range(len(votes))),seed,i) for i in range(2 if smoke else EPOCHS)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,rounds)))
    losses = []
    for batches in rounds:
        values = []
        for batch in batches:
            at = torch.tensor(batch,device='cuda')
            v = votes.index_select(0,at)
            y = labels.index_select(0,at)
            require(len(batch)==len(set(batch)),'Repeated anchor in the same batch')
            loss = overlap(law.decisions(obj,v),y,at)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(torch.stack((loss.detach(),norm)))
        value,norm = torch.stack(values).mean(0).tolist()
        losses.append(dict(loss=value,norm=norm))
    require(losses[0]['norm']>0. and all(q.isfinite().all() for q in params),'No learning')
    return dict(losses=losses,weights={k:p.detach().tolist() for k,p in obj.named_parameters()},
                size=sum(p.numel() for p in params if p.requires_grad))


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    data = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==stamps(fold) and
            data['epochs']==EPOCHS and data['size']==COUNT and len(data['fit'])==2 and
            all(len(r['losses'])==EPOCHS for r in data['fit']),'Changed overlap procedure')
    return [ref.restore('raw',r) for r in data['fit']]


def main(args):
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    images = field.control.prev.select(data,'pyramid')
    source = net.signature['checkpoint']
    for fold in args.folds:
        start = monotonic()
        train,hold = old.fit.fits.split(data,folds,fold)
        arms = []
        for arm in args.arms:
            if (args.out/arm/str(fold)/'record.json').exists() and args.resume:
                read(arm,fold,train,hold,source,inputs,args.out)
            else:
                arms.append(arm)
        if not arms:
            continue
        banks,stats = build(net,images,data,gt,train,hold,fold,args.smoke,arms)
        print('cache',fold,len(stats['anchors']),stats['checks'][0],round(monotonic()-start,2),flush=True)
        for arm in arms:
            tic = monotonic()
            row = [fit_arm(arm,banks[s],s,args.smoke) for s in t.SEEDS]
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row[0]['losses'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            meta = dict(arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
                        epochs=EPOCHS,size=COUNT,inputs=inputs,source=source,prior=stamps(fold))
            (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del banks
        gc.collect()
        torch.cuda.empty_cache()
    require(files()==inputs,'Changed training sources')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--folds',nargs='+',type=int,choices=[-1,0,1,2,3],default=[0,1,2,3,-1])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    main(p.parse_args())
