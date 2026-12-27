"""Ray vs area targets compared on actual held-out occupied voxel locations."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import support_v262 as tested, train_v265 as train_model
job,field,x = tested.job,tested.field,tested.x
require,digest = tested.require,tested.digest
OUT = Path('experiment_reports/v265_support')


def confusion(trace,site,gt):
    # Occupied truth only. Keep all misses in the last (abstention) column.
    q = trace[site,:17].square()
    top = torch.where(q.sum(1)>0.,q.argmax(1),17)
    return torch.bincount(gt*18+top,minlength=306).reshape(17,18).numpy()


def evaluate(cm):
    true = cm.sum(1)
    pred = cm[:,:17].sum(0)
    tp = np.diag(cm)
    union = true+pred-tp
    score = tp/np.maximum(union,1)
    return [dict(category=str(i),n=int(true[i]),tp=int(tp[i]),fp=int(pred[i]-tp[i]),iou=score[i],
                 recall=tp[i]/max(true[i],1),precision=tp[i]/max(pred[i],1)) for i in range(17)]


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and len(set(args.models))==len(args.models),'Expected fresh reports')
    torch.set_num_threads(1)
    original,pack = x.f.labels.open_train()
    data = job.select(original,'pyramid')
    (prob,_,_),_ = x.f.labels.load(original)
    labels,masks = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    cms = {kind:np.zeros((4,17,18),np.int64) for kind in args.models}
    totals = {kind:np.zeros((4,1,17,7)) for kind in args.models}
    for fold in range(4):
        train,hold = x.outer.split(data,folds,fold)
        priors = {kind:train_model.load(kind,fold,train,hold,6,'cpu') for kind in args.models}
        for j in hold:
            image,k,e = x.c.frame(data,j,'cpu')
            xyz = x.t.space.frustum(k,e)
            _,ok = x.f.labels.cell_indices(xyz)
            rays = field.lookup(field.centers(2,'cpu'),k,e)
            p,active = map(x.o.flatten,(x.o.images(prob[j],xyz.shape[:-1]),ok))
            token = data.ids[j]
            site,gt = tested.occupied(labels[token],masks[token])
            for kind,prior in priors.items():
                z,a = map(x.o.flatten,prior(job.separate(image)[1],xyz))
                trace = field.trace(rays,p,z,a,active,'paired')
                require(torch.isfinite(trace).all(),'Nonfinite image votes')
                totals[kind][fold,0] += tested.tally(trace,site,gt)
                cms[kind][fold] += confusion(trace,site,gt)
        print('fold',fold,flush=True)
    rows,classes = [],[]
    for kind,mat in cms.items():
        require(np.array_equal(mat.sum(2),totals[kind][:,0,:,0]),'Unpaired labels')
        require(np.array_equal(np.diagonal(mat,axis1=1,axis2=2),totals[kind][:,0,:,2]),'Missing hit')
        require(np.array_equal(mat.sum(2),cms[args.models[0]].sum(2)),'Different truth counts')
        rows.extend(tested.summarize(totals[kind],kind,['paired']))
        for i in [-1,*range(4)]:
            classes.extend(dict(model=kind,fold=i,**v) for v in evaluate(mat.sum(0) if i<0 else mat[i]))
    args.out.mkdir(parents=True)
    tested.audit.write(args.out/'coverage.csv',rows)
    tested.audit.write(args.out/'classes.csv',classes)
    np.savez_compressed(args.out/'counts.npz',**cms)
    paths = [Path(__file__),Path(tested.__file__),Path(train_model.__file__),train_model.OUT/'summary.json']
    rec = dict(inputs={**job.input_files(['pyramid']),**{str(k):digest(k) for k in paths}},
               outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--models',nargs='+',choices=train_model.MODES,default=train_model.MODES)
    main(p.parse_args())
