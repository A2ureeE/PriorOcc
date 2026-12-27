"""Check the linear response to observed history before a streaming trial."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import reserve_v241 as h, train_v234 as train, audit_v211

t,f,o,c,v = train.t,train.f,train.o,train.v.c,train.v
digest,require = train.digest,train.require


@torch.no_grad()
def main(args):
    require(not args.out.exists(),'Fresh training-only output required')
    torch.set_num_threads(1 if args.device=='cpu' else 2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = t.cache.ref.Reference(args.source).to(args.device).eval()
    prior = f.load(0).to(args.device).eval()
    data,pack = f.labels.open_train()
    values,order,rec = train.replay.archive(data)
    require(rec['source']==model.signature['checkpoint'],'Unmatched spatial weights')
    rows = []
    last = None
    for j,i in enumerate(data.ids):
        x,k,e = c.frame(data,j,args.device)
        bev,p,visual,sites,ratio,active = v.project(model,x,k,e)
        active = torch.zeros_like(active.flatten()).scatter_(0,sites.depth,True).view_as(active)
        raw = model.spatial(bev)[0].float().softmax(3).half().contiguous()
        if j in order:
            t.mini_scores.validate_step(data.ids,data.scenes,j,4,data.anchors)
            require(last is not None and data.geometry['gaps'][j].min()>0,'Cold start cannot use history')
            motion = data.geometry['prev2cur'][j,1]
            xyz = t.space.frustum(k,e)
            z,a = prior(x,xyz)
            plan = o.factorize(p,active,a,z)
            g = values[order[j]].to(args.device)
            for name,pose,history in [('history',motion,last),('unregistered',None,last),
                                       ('shifted',motion,last.roll(50,1)),('current',None,raw)]:
                evidence = h.evidence(xyz,pose,history,o.flatten(z))
                for mode in h.MODES:
                    delta = h.movement(plan,evidence,mode)
                    err = delta.sum(1).abs().max()
                    require(err<2.e-6 and (delta+plan.mass).min()>-1.e-7
                            and (delta[~evidence.covered]==0).all(),'Nonlocal evidence movement')
                    change = (delta[None]*g).sum((1,2))
                    rows.append(dict(j=j,scene=data.scenes[j],source=name,mode=mode,
                         current=float(change[0]),future=float(change[1]),error=float(err),
                         moved=float(.5*delta.abs().sum()/plan.mass.sum())))
            if order[j]%40==0:
                print(order[j],rows[-1],flush=True)
            if args.smoke and order[j]==1:
                break
        last = raw
    args.out.mkdir(parents=True)
    summary = []
    for source,mode in dict.fromkeys((x['source'],x['mode']) for x in rows):
        group = [x for x in rows if x['source']==source and x['mode']==mode]
        require(len(group)==(2 if args.smoke else 206),'Incomplete')
        for scene in ['all',*sorted(set(r['scene'] for r in group))]:
            q = group if scene=='all' else [r for r in group if r['scene']==scene]
            stats = {k:np.mean([r[k] for r in q]) for k in ('current','future','moved')}
            summary.append(dict(source=source,mode=mode,scene=scene,n=len(q),
                                both=sum(r['current']<0 and r['future']<0 for r in q),**stats))
            if scene=='all' and source=='history':
                print(mode,round(stats['current'],6),round(stats['future'],6),summary[-1]['both'])
    audit_v211.write(args.out/'rows.csv',rows)
    audit_v211.write(args.out/'summary.csv',summary)
    files = [Path(__file__),Path(h.__file__),Path(v.__file__),v.REPORT,f.REPORT,
             args.out/'rows.csv',args.out/'summary.csv']
    report = dict(training_only=True,prior_all_train=True,smoke=args.smoke,device=args.device,
                  source=model.signature['checkpoint'],teacher='loss gradient for measurement only',
                  signatures={p.name:digest(p) for p in files})
    (args.out/'probe.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--device',default='cpu',choices=('cuda','cpu'))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
