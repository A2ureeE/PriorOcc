"""Separate conditional classification on known surfaces from dense occupancy.

No training. Fixed OOF students are inspected at labels of the held log.
There are no free cells in this diagnostic. It is not an occupancy score.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import csv
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import field_v290 as field, limit_v288 as previous

m,x,f,fits = field.m,field.x,field.f,field.fits
digest,require = fits.digest,fits.require
ARMS = tuple(a for a in field.ARMS if a!='height_reverse')
ROOT = Path('experiment_reports/v290_ray')
GROUPS = ('all','multiple','within','within_mobile','within_static','between','vru','vru_between')


def inputs():
    files = [Path(__file__),Path(field.__file__),Path(previous.__file__),Path(previous.ownership.__file__),
             previous.ROOT/'scores.csv',previous.prev.trained.OUT/'summary.json']
    files.extend(fits.ROOT/k/str(i)/'record.json' for k in m.MODES for i in range(4))
    return {**fits.files(),**{str(q):digest(q) for q in files}}


def laws(students,image,direction,origin,p,valid,i,d):
    z,a = students['legacy'].rows(image,direction)
    base = previous.ownership.assign(p,valid,a.sigmoid(),z,'paired')
    w = base.mass[i,d,None]
    conditional = base.joint(i,d)/w.clamp_min(1.e-30)
    yield 'legacy',torch.where(w>=1.e-30,conditional,base.classes[i])
    yield 'oldflat',base.classes[i]
    for arm in ('flat','range','height','height_wrong','displaced','clear','roll'):
        prior = students[arm.split('_')[0]]
        features = m.shift(image) if arm in ('height_wrong','displaced') else image
        z,a,phi = prior.field(features,direction,origin,p)
        yield arm,m.evaluate(z,a,phi,i,d).softmax(1)
        if arm=='height':
            r,b = torch.where(valid)
            mass = p[r,b,None]*m.evaluate(z,a,phi,r,b).softmax(1)
            total = (p*valid).sum(1,keepdim=True)
            mean = torch.zeros_like(z).index_add_(0,r,mass)/total.clamp_min(1.e-30)
            yield 'height_mean',torch.where(total[i]>=1.e-30,mean[i],z.softmax(1)[i])
            yield 'height_image',z.softmax(1)[i]


def inspect(students,frame,direction,origin,p,valid,y):
    require((valid|(y==255)).all().item(),'Labels off the projection')
    i,d = torch.where(y<17)
    truth = y[i,d].long()
    masks = dict(previous.strata(y))
    tag = torch.stack([masks[g][i] for g in GROUPS]).double()
    w = p[i,d].double()
    denom = torch.zeros(len(y),dtype=w.dtype).index_add_(0,i,w.sqrt())
    cost = w.sqrt()/denom[i].clamp_min(1.e-30)
    result,counts = {},{}
    for name,q in laws(students,x.o.flatten(frame),direction,origin,p,valid,i,d):
        torch.testing.assert_close(q.sum(1),torch.ones_like(q[:,0]),rtol=1.e-5,atol=1.e-6,msg=lambda message:name+' '+message)
        prob = q.gather(1,truth[:,None]).flatten().double()
        winner = q.argmax(1)
        metrics = torch.stack((w,w*prob,cost,-cost*prob.clamp_min(1.e-30).log(),
                               torch.ones_like(w),(winner==truth).double()),1)
        result[name] = (tag@metrics).numpy()
        counts[name] = torch.bincount(17*truth+winner,minlength=289).reshape(17,17).numpy()
    require(list(result)==list(ARMS),'Changed experiment order')
    return np.stack(list(result.values())),np.stack(list(counts.values()))


def tables(folds,stats,cm):
    rows,labels = [],[]
    for split,where in [('all',folds>=0)]+[('log'+str(j),folds==j) for j in range(4)]:
        totals = stats[where].sum(0)
        matrix = cm[where].sum(0)
        for j,key in enumerate(ARMS):
            for group,(w,good,n,ce,k,hits) in zip(GROUPS,totals[j]):
                rows.append(dict(split=split,model=key,group=group,weight=w,correct=100*good/max(w,1.e-30),
                                 rays=round(n),nll=ce/max(n,1.),sites=int(k),accuracy=100*hits/max(k,1.)))
            for c in range(17):
                tp = int(matrix[j,c,c])
                fp,fn = int(matrix[j,:,c].sum())-tp,int(matrix[j,c].sum())-tp
                labels.append(dict(split=split,model=key,category=c,tp=tp,fp=fp,fn=fn,
                                   precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn)))
    return rows,labels


def validate(rows):
    with (previous.ROOT/'scores.csv').open() as stream:
        reference = {(r['split'],r['group']):r for r in csv.DictReader(stream)}
    for r in rows:
        ref = reference[r['split'],r['group']]
        np.testing.assert_allclose(float(ref['observed']),r['weight'],rtol=1.e-6)
        require(int(ref['visits'])==r['sites'],'Different supervised pairs')
        if r['model'] in ('legacy','oldflat'):
            expected = float(ref['paired' if r['model']=='legacy' else 'independent'])
            np.testing.assert_allclose(expected,r['correct'],atol=5.e-5)


@torch.inference_mode()
def run(out):
    require(not out.exists(),'Need a new output')
    torch.set_num_threads(2)
    start = monotonic()
    sources = inputs()
    data,_ = f.labels.open_train()
    folds = x.outer.grouping(data)
    bank = f.Bank()
    np.testing.assert_array_equal(folds,bank.folds)
    images = fits.v.taps.taps.read('pyramid')
    height = torch.from_numpy(data.geometry['lidar'])[:,:,2,3].repeat_interleave(704,dim=1).float()
    valid = bank.valid
    values = [None]*len(folds)
    for fold in range(4):
        train,hold = fits.split(data,folds,fold)
        students = {k:field.load(k,fold,train,hold,device='cpu') for k in m.MODES}
        students['legacy'] = field.reference(fold,train,hold,'cpu')
        for j in hold:
            require(values[j] is None,'Overlap')
            values[j] = inspect(students,images[j],bank.d[j],height[j],bank.p[j],valid[j],bank.y[j])
        print(fold,round(monotonic()-start,2),flush=True)
    stats,cm = (np.stack(a) for a in zip(*values))
    rows,labels = tables(folds,stats,cm)
    validate(rows)
    require(sources==inputs(),'Changed weights or source')
    out.mkdir(parents=True)
    for name,table in [('scores',rows),('classes',labels)]:
        previous.prev.utils.write(out/(name+'.csv'),table)
    np.savez_compressed(out/'counts.npz',stats=stats,cm=cm.astype('i4'),arms=ARMS,groups=GROUPS,
                        folds=folds,tokens=data.geometry['tokens'])
    record = dict(inputs=sources,outputs={p.name:digest(p) for p in out.iterdir()},
                  columns=['mass','correct_mass','ray_weight','nll','sites','hits'],seconds=monotonic()-start)
    (out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    for r in rows:
        if r['split']=='all' and r['group']=='all':
            print(r['model'],round(r['correct'],5),round(r['nll'],6),round(r['accuracy'],4))


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('--out',type=Path,default=ROOT)
    run(arg.parse_args().out)
