"""Probe the exact full-frame reads and selected training tensors for v26.4."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v264 as v

x,bank,require,digest = v.x,v.bank,v.require,v.digest


@torch.no_grad()
def main(args):
    require(not args.out.exists(),'New report required')
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    y = x.t.train.score_targets(pack,data.ids)
    train,hold = x.outer.split(data,x.outer.grouping(data),0)
    a,b = train[:5],hold[:6]
    train_gt,dev_gt = x.subset(data,y,train),x.subset(data,y,hold)
    sample = bank.prepare_train(data,train_gt,train,x.t.SEEDS)
    plan = bank.prepare_eval(data,dev_gt,hold)

    prior = v.load('self',0,train,hold)
    obs = v.View(model,prior,'same','original',False)
    actual = bank.samples(obs,data,sample[:len(a)],x.t.SEEDS)
    # Use full references for the selected current and future starts.
    # The original sampler expects the full split label dictionary and
    # nonempty starts, so use the original implementation of every draw.
    selection = torch.tensor(0.,device='cuda')
    for step in sample[:len(a)]:
        if step.maps is None:
            continue
        j = step.index
        pose = x.t.get_pose(data.geometry,j)
        reference = torch.stack([x.t.fp.indices(pose,k,200,200,'cuda').T for k in range(5)]).long()
        torch.testing.assert_close(reference,step.maps.cuda().long(),atol=0,rtol=0)
        raw,field = obs(*x.c.frame(data,j))
        old,prior_field = obs(*x.c.frame(data,j-1))
        for seed in x.t.SEEDS:
            i = data.ids[j]
            ids,truth = x.t.draws([train_gt[0][i+k] for k in range(5)],
                                  [train_gt[1][i+k] for k in range(5)],j,seed)
            slot = sum(s.maps is not None for s in sample if s.index<j)
            torch.testing.assert_close(actual[seed][1][slot],truth)
            ids = ids.cuda()
            votes = x.t.w.selected_votes(raw[None],old[None],reference[None],ids[None])
            trace = x.tr.gather(field,prior_field,reference,ids,2)
            ref = torch.cat([votes.half(),trace],-1)
            selection = torch.maximum(selection,(actual[seed][0][slot].cuda()-ref).abs().max().float())
    require(selection<.002,'Sample changes exceed FP16 accumulation tolerance')
    parent = v.BASE/'0'/'record.json'
    rec = json.loads(parent.read_text())
    require(rec['train']==train and rec['hold']==hold,'Mismatched reference')
    heads = {name:x.v.restore(value['config']) for name,value in rec['training'].items()}
    names,cm = bank.score(obs,data,plan[:len(b)],heads,verify=dev_gt)
    require(np.array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1])),'Scores incompatible')
    tapped = v.prev.select(data,'pyramid')
    activations = {}
    for key in ('pyramid','clear','roll'):
        prior = v.load(key,0,train,hold)
        frame = x.c.frame(tapped,b[0])
        probe = v.View(model,prior,'coupled','paired',True)
        raw,trace = probe(*frame)
        require(torch.isfinite(raw).all() and torch.isfinite(trace).all(),'Bad projection')
        activations[key] = [float(raw.norm()),float(trace.float().norm())]
    require(len(set(tuple(v) for v in activations.values()))==3,'Teacher interventions are identical')
    meta = dict(train=a,hold=b,max_selected_error=float(selection),modes=names,activation=activations,
                scored=int(cm[0].sum()),program=digest(Path(__file__)),reference=digest(parent),
                inputs=v.inputs(['pyramid','clear','roll','self']))
    args.out.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(meta['scored'],meta['max_selected_error'],activations)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
