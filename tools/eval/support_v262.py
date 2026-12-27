"""How much occupied evidence is omitted by forward splatting?

Read only held-out image predictions. Score the raw evidence before any
spatial/temporal fitting. Empty and unlabeled space are excluded from this
diagnostic; counting all occupied labels includes unprojectable targets.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v262 as job, audit_v255 as audit
x,field,require,digest = job.x,job.field,job.require,job.digest
GROUPS = dict(all=tuple(range(17)),vru=(2,6,7),pedestrian=(7,),vehicles=(3,4,5,9,10),trailer=(9,),
              road=(11,12,13,14),structure=(15,16))
MODES = ('original','flat','density','survive','behind','paired','reverse','mismatch')


def occupied(labels,mask):
    good = mask.flatten()&(labels.flatten()<17)
    ids = good.nonzero().flatten()
    return x.tr.compact(ids,2),labels.flatten()[ids].long()


def tally(trace,site,gt):
    score = trace[site,:17].square()
    mass = score.sum(1)
    covered = mass>0.
    top = torch.where(covered,score.argmax(1),17)
    hit = top==gt
    true = score.gather(1,gt[:,None])[:,0]
    conditional = true/mass.clamp_min(1.e-15)
    prob = torch.where(covered,conditional,1./17.)
    values = torch.stack([torch.ones_like(mass),covered.float(),hit.float(),mass,true,
                          prob,-prob.clamp_min(1.e-8).log()],1).double()
    return torch.zeros((17,7),dtype=torch.double).index_add_(0,gt,values).numpy()


def record(fold,source,mode,category,stats):
    n,p,h,m,d,v,loss = stats
    if not n:
        return None
    return dict(fold=fold,prior=source,mode=mode,group=category,n=int(n),covered=int(p),hit=int(h),
                coverage=p/n,accuracy=h/n,conditional=h/max(p,1.),strength=m/n,
                evidence=d/n,probability=v/n,nll=loss/n)


def summarize(tables,source,modes):
    rows = []
    for fold in [-1,*range(4)]:
        for i,mode in enumerate(modes):
            stats = tables[:,i].sum(0) if fold<0 else tables[fold,i]
            for key,group in GROUPS.items():
                row = record(fold,source,mode,key,stats[list(group)].sum(0))
                if row:
                    rows.append(row)
    return rows


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'New experiment only')
    torch.set_num_threads(1)
    original,pack = x.f.labels.open_train()
    (prob,_,_),_ = x.f.labels.load(original)
    labels,masks = x.t.train.score_targets(pack,original.ids)
    folds = x.outer.grouping(original)
    rows,tallies = [],{}
    for source in args.priors:
        start = time.monotonic()
        data = job.select(original,source)
        tables = np.zeros((4,len(args.modes),17,7))
        for fold in range(4):
            train,hold = x.outer.split(data,folds,fold)
            prior = job.load(source,fold,train,hold,6,'cpu')
            for j in hold:
                image,k,e = x.c.frame(data,j,'cpu')
                xyz = x.t.space.frustum(k,e)
                z,a = prior(job.separate(image)[1],xyz)
                loc,ok = x.f.labels.cell_indices(xyz)
                p = x.o.images(prob[j],xyz.shape[:-1])
                values = field.inputs(k,e,xyz,p,z,a,ok)
                token = data.ids[j]
                site,gt = occupied(labels[token],masks[token])
                for i,mode in enumerate(args.modes):
                    if mode=='original':
                        trace = x.tr.reduce(*map(x.o.flatten,(p,ok,loc,z,a)),'paired',2)
                    else:
                        trace = field.trace(*values,mode)
                    require(torch.isfinite(trace).all(),'Nonfinite evidence')
                    tables[fold,i] += tally(trace,site,gt)
            print(source,fold,round(time.monotonic()-start,1),flush=True)
        require(np.all(tables[:,:,:,0]==tables[:,:1,:,0]),'Methods see different labels')
        rows.extend(summarize(tables,source,args.modes))
        tallies[source] = tables
        del data
    args.out.mkdir(parents=True)
    audit.write(args.out/'coverage.csv',rows)
    np.savez_compressed(args.out/'support.npz',**tallies)
    rec = dict(inputs={**job.input_files(args.priors),str(Path(__file__)):digest(Path(__file__)),
                       str(x.f.labels.REPORT):digest(x.f.labels.REPORT)},
               modes=args.modes,outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--priors',nargs='+',default=['self','balanced'])
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    main(parser.parse_args())
