"""Finite-step check on the same training losses used to derive a swap.

Not a held-out result. Future ground truth enters the teacher priorities;
the upper diagnostic is never a valid deployment path or model selection
metric. No ground-truth signal enters baseline, features or temporal poses.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import value_v233 as v, dual_v233 as d, audit_v211

require,digest,t,o = v.require,v.digest,v.t,v.o
MODES = ('base','common','opposite','mean','now','future','untyped')


def archive(train,root=v.ARCHIVE,report=v.REPORT,smoke=False):
    info = json.loads(report.read_text())
    bank = root/'values.npy'
    require(info['smoke']==smoke and info['train_only'] and info['support']=='all_restore'
            and info['head_seed']==0 and info['programs']['value_v233.py']==digest(Path(v.__file__))
            and info['archive']==digest(t.cache.REPORT) and info['sha']==digest(bank),
            'Unverified training gradients')
    x = np.load(bank,mmap_mode='c',allow_pickle=False)
    idx = {int(r['j']):i for i,r in enumerate(info['rows'])}
    require(list(idx)==sorted(train.anchors)[:(2 if smoke else 206)] and x.shape==(len(idx),2,4224,88)
            and x.dtype==np.float32 and train.name=='train','Teacher order mismatch')
    return torch.from_numpy(x),idx,info


def priority(roles,g,mode):
    if mode=='base':
        return torch.full_like(g[0],.5)
    h = d.teacher(roles,*g,'common' if mode in ('opposite','untyped') else mode)
    return 1.-h.priority if mode=='opposite' else h.priority


def edit(bev,visual,sites,ratio,roles,field):
    changed = d.exchange(roles,field)
    change = changed.total-roles.total
    table = o.images(change,(len(visual),88,*visual.shape[2:]))
    return bev+ratio*t.space.pool(sites,table,visual),change,changed


def score(head,raw,prev,pose,j,i,gt):
    labels,masks = gt
    terms,cm = [],[]
    for k in range(5):
        table = t.fp.indices(pose,k,200,200,raw.device).T.long()
        y = labels[i+k]
        keep = (masks[i+k]&(y<18)).view(-1).nonzero().flatten()
        y = y.view(-1)[keep].long().to(raw.device)
        pair = t.w.selected_votes(raw,prev,table[None,None],keep.to(raw.device)[None,None])[0]
        prob = v.distribution(head,pair,k)
        terms.append(float(t.fp.tr.objective(prob,y)))
        cm.append(torch.bincount(y*18+prob.argmax(1),minlength=324).reshape(18,18).int().cpu().numpy())
    return terms[0],float(np.mean(terms[1:])),np.stack(cm)


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Use new training-only diagnostic output')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,pack = v.lift.f.labels.open_train()
    values,idx,info = archive(train,args.bank,args.report,args.smoke)
    model = t.cache.ref.Reference(args.source).to(args.device).eval()
    prior = v.lift.f.load(0).to(args.device)
    heads,sig = v.ref.heads()
    require(sig==info['temporal'] and info['source']==model.signature['checkpoint'],'Model drift')
    head = heads[0].to(args.device)
    gt = t.train.score_targets(pack,train.ids)
    rows,counts = [],[]
    previous = None
    for j,i in enumerate(train.ids):
        inputs = v.c.frame(train,j,args.device)
        bev,p,visual,sites,ratio,active = v.project(model,*inputs)
        # A coordinate inside the physical domain can round up to address
        # 200 in FP32. Only mass actually present may move.
        active = torch.zeros_like(active.flatten()).scatter_(0,sites.depth,True).view_as(active)
        raw = model.spatial(bev)
        if j not in idx:
            previous = raw
            continue
        t.mini_scores.validate_step(train.ids,train.scenes,j,4,train.anchors)
        require(previous is not None and train.geometry['gaps'][j].min()>0,'Unregistered observation')
        pose = t.get_pose(train.geometry,j)
        z,a = prior(inputs[0],t.space.frustum(*inputs[1:]))
        plan = o.factorize(p,active,a,z)
        g = values[idx[j]].to(args.device)
        rec = info['rows'][idx[j]]
        ref = None
        matrices = []
        for mode in MODES:
            roles = d.split(plan.mass,plan.mass*plan.share if mode=='untyped' else plan.mobile)
            field = priority(roles,g,mode)
            grid,change,after = edit(bev,visual,sites,ratio,roles,field)
            error = max(float((first.sum(1)-last.sum(1)).abs().max()) for first,last in zip(roles,after))
            require(error<2.e-6 and (after.mobile>=-1.e-8).all() and (after.background>=-1.e-8).all(),
                    'Invalid exchange or class marginal drift')
            x,y,cm = score(head,raw if mode=='base' else model.spatial(grid),previous,pose,j,i,gt)
            if mode=='base':
                require(abs(x-rec['current'])<.002 and abs(y-rec['future'])<.002,'Wrong reference loss')
                ref = (x,y)
            gradients = (change[None]*g).sum((-2,-1)).cpu().tolist()
            if mode=='common':
                require(max(gradients)<1.e-5,'Not a first-order improvement')
            matrices.append(cm)
            rows.append(dict(j=j,scene=train.scenes[j],mode=mode,now=x,future=y,
                             step_now=x-ref[0],step_future=y-ref[1],first_now=gradients[0],
                             first_future=gradients[1],margin_error=error,
                             moved=float(.5*change.abs().sum()/roles.total.sum())))
        counts.append(np.stack(matrices))
        previous = raw
        if len(counts)%25==1:
            print(j,rows[-len(MODES)+1],flush=True)
        if len(counts)==len(idx):
            break
    require(len(counts)==len(idx),'Incomplete')
    args.out.mkdir(parents=True)
    audit_v211.write(args.out/'steps.csv',rows)
    path = args.out/'train.npz'
    cm = np.stack(counts)
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[:,:1].sum(-1),cm.shape[:-1]))
    np.savez_compressed(path,counts=cm,positions=list(idx),modes=MODES)
    summary = []
    for name,totals in zip(MODES,cm.sum(0)):
        group = [r for r in rows if r['mode']==name]
        row = dict(mode=name,**audit_v211.calculate(totals))
        for k in ('step_now','step_future','first_now','first_future','moved'):
            row[k] = np.mean([r[k] for r in group])
        row['both_better'] = sum(r['step_now']<0. and r['step_future']<0. for r in group)
        summary.append(row)
        print(name,*(round(row[k],5) for k in ('now','future','step_now','step_future','first_now','first_future')))
    audit_v211.write(args.out/'summary.csv',summary)
    files = [Path(__file__),Path(d.__file__),args.report,path,args.out/'steps.csv',args.out/'summary.csv']
    data = dict(training_only=True,uses_future_labels=True,smoke=args.smoke,
                sources={p.name:digest(p) for p in files})
    (args.out/'sources.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--bank',type=Path,default=v.ARCHIVE)
    parser.add_argument('--report',type=Path,default=v.REPORT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
