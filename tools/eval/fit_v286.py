"""Pair semantic corrections with original predictions on omitted drives."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v283 as old, semantic_v286 as sem
from tools.eval import audit_v280 as labels

require,digest = old.require,old.digest
VARIANTS = ('plain','balanced')
OUT = Path('experiment_reports/v286')


def files():
    paths = [Path(__file__),Path(sem.__file__),Path(labels.classes.__file__),old.OUT/'record.json']
    return {**old.inputs(),**{str(p):digest(p) for p in paths}}


def frame(frames,prior,j,training):
    phi,q,hits,where,y,z = frames.frame(prior,j,training)
    a = sem.state(phi,q,hits,where,len(y))
    b = sem.state(phi,sem.geom.wrong(q),hits,where,len(y))
    return a,b,y.long(),z


def train(frames,train_ids,prior,variants):
    count = sum(min(frames.meta[j]['voxels'],old.COUNT) for j in train_ids)
    d = torch.empty(count,sem.D)
    a = torch.empty(count,sem.C,sem.D)
    b = torch.empty_like(a)
    target = torch.empty(count,dtype=torch.long)
    logits = torch.empty(count,sem.C)
    seen = 0
    for j in train_ids:
        data,wrong,y,z = frame(frames,prior,j,True)
        use = y<sem.C
        sl = slice(seen,seen+int(use.sum()))
        d[sl],a[sl],b[sl] = data.depth[use],data.same[use],wrong.same[use]
        target[sl],logits[sl] = y[use],z[use,:sem.C]
        seen = sl.stop
    aligned = sem.Inputs(d[:seen],a[:seen])
    shifted = sem.Inputs(d[:seen],b[:seen])
    y,z = target[:seen],logits[:seen]
    fitted,records = {},{}
    for variant in variants:
        for arm in sem.TASKS:
            data = shifted if arm.endswith('shift') else aligned
            w,rec = sem.fit(data,z,y,arm,variant=='balanced')
            fitted.setdefault(variant,{})[arm] = w
            records.setdefault(variant,{})[arm] = rec
        print(variant,seen,[rec['steps'] for rec in records[variant].values()],flush=True)
    return fitted,dict(records=records,labels=torch.bincount(y,minlength=17).tolist())


def assess(frames,hold,prior,fitted,variants,cm,loss):
    for j in hold:
        data,wrong,y,z = frame(frames,prior,j,False)
        use = y<17
        mask = z.argmax(1)<17
        idx = torch.nonzero(use).flatten()
        for r,variant in enumerate(variants):
            for m,(arm,added) in enumerate(sem.infer(data,wrong,fitted[variant])):
                require(sem.TESTS[m]==arm and torch.isfinite(added).all(),'Mismatched or invalid log odds')
                v = z[:,:17]+added
                pred = v.argmax(1)
                conditional = (y*18+pred)[use]
                visible = y*18+torch.where(mask,pred,17)
                if m==0:
                    require(torch.equal(visible,y*18+z.argmax(1)),'Initial decision changed')
                cm[r,m,0,j] = torch.bincount(conditional,minlength=324).view(18,18).numpy()
                cm[r,m,1,j] = torch.bincount(visible,minlength=324).view(18,18).numpy()
                ce = -v[use].log_softmax(1)[torch.arange(len(idx)),y[use]]
                loss[r,m,j] = torch.bincount(y[use],weights=ce.double(),minlength=17).numpy()


def tables(root,cm,loss,folds,variants):
    rows,details = [],[]
    splits = [('all',folds>=0)]+[('log'+str(i),folds==i) for i in range(4)]
    splits += [('except'+str(i),folds!=i) for i in range(4)]
    for tag,mask in splits:
        for r,name in enumerate(variants):
            for i,model in enumerate(sem.TESTS):
                ce = loss[r,i,mask].sum(0)
                for k,kind in enumerate(('conditional','covered')):
                    mat = cm[r,i,k,mask].astype(np.int64).sum(0)
                    hit,total = mat.diagonal(),mat.sum(1)
                    fp = mat.sum(0)-hit
                    iou = 100.*hit/np.maximum(1.,total+fp)
                    assert total[17]==0 or kind=='covered'
                    seen = total[:17]>0
                    per = ce/np.maximum(1,total[:17])
                    row = dict(split=tag,training=name,model=model,kind=kind,
                               n=total.sum(),ce=ce.sum()/total[:17].sum(),mean_ce=per[seen].mean(),
                               miou=iou[:17].mean(),vru=iou[[2,6,7]].mean(),bike=iou[2],moto=iou[6],
                               ped=iou[7],car=iou[4],trailer=iou[9],no_trailer=np.delete(iou[:17],9).mean())
                    rows.append(row)
                    if tag=='all' and k==1:
                        print(name,model,*[round(float(row[q]),5) for q in ('ce','miou','vru')])
                    if not tag.startswith('except'):
                        for c in range(17):
                            details.append(dict(split=tag,training=name,model=model,kind=kind,
                                   category=labels.classes.CATEGORIES[c],n=total[c],tp=hit[c],fp=fp[c],
                                   iou=iou[c],ce=per[c]))
    old.utils.write(root/'scores.csv',rows)
    old.utils.write(root/'classes.csv',details)


@torch.no_grad()
def main(args):
    torch.set_num_threads(args.threads)
    require(not args.out.exists(),'New report only')
    stamp = files()
    require(json.loads((old.OUT/'record.json').read_text())['inputs']==old.inputs(),'Different frame setup')
    start = monotonic()
    frames = old.Frames(args.seed)
    n = len(frames.folds)
    shape = (len(args.variants),len(sem.TESTS))
    cm = np.zeros((*shape,2,n,18,18),'i4')
    loss = np.zeros((*shape,n,17))
    report = {}
    for i in range(4):
        ids,hold = old.x.outer.split(frames.data,frames.folds,i)
        prior = old.trained.load('center',i,ids,hold,device='cpu')
        t = monotonic()
        fitted,record = train(frames,ids,prior,args.variants)
        gc.collect()
        assess(frames,hold,prior,fitted,args.variants,cm,loss)
        report[i] = dict(train=ids,hold=hold,seconds=monotonic()-t,**record)
        print('completed',i,round(monotonic()-start,2),flush=True)
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0,0].sum(-1),cm.shape[:-1]))
    np.testing.assert_array_equal(cm[:,:,1,:,:,17],np.broadcast_to(cm[0,0,1,:,:,17],cm[:,:,1,:,:,17].shape))
    with np.load(old.OUT/'counts.npz',allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['tokens'],frames.data.geometry['tokens'])
        np.testing.assert_array_equal(ref['cm'][0],cm[0,0,1])
    require(files()==stamp,'Changed classifier')
    args.out.mkdir(parents=True)
    tables(args.out,cm,loss,frames.folds,args.variants)
    np.savez_compressed(args.out/'counts.npz',cm=cm,loss=loss,arms=sem.TESTS,variants=args.variants,
                        folds=frames.folds,tokens=frames.data.geometry['tokens'])
    meta = dict(seed=args.seed,folds=report,samples=old.COUNT,variants=args.variants,inputs=stamp,
                seconds=monotonic()-start,outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
