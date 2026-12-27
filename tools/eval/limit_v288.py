"""Diagnose categorical versus binary coupling under fixed image marginals.

Every predicted allocation is computed without labels. Only the explanatory
upper bounds receive true labels. They are never exported as input features.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v283 as prev
from tools.eval import ownership_v221 as ownership

x,f,require,digest = prev.x,prev.x.f,prev.require,prev.digest
ROOT = Path('experiment_reports/v288')
NAMES = ('independent','paired','reverse','ordered','near','binary_upper','class_upper')


def fill(mass,amount,scores):
    """Allocate a fixed budget to the largest score, splitting the last site."""
    if mass.shape!=scores.shape or amount.shape!=(len(mass),1):
        raise ValueError('Expected one score per interval')
    order = scores.argsort(dim=-1,descending=True,stable=True)
    sorted_mass = mass.gather(1,order)
    before = torch.nn.functional.pad(sorted_mass[:,:-1].cumsum(1),(1,0))
    taken = torch.minimum(sorted_mass,(amount-before).clamp_min(0.))
    return torch.zeros_like(mass).scatter_(1,order,taken)


def allocate(p,valid,z,a):
    pos = ownership.assign(p,valid,a.sigmoid(),z,'paired')
    neg = ownership.assign(p,valid,a.sigmoid(),z,'reverse')
    m = pos.mass.double()
    amount = pos.share.double()*m.sum(1,keepdim=True)
    sorted_mass = fill(m,amount,a)
    near = torch.arange(m.size(1)).expand_as(m)
    first = fill(m,amount,-near)
    cases = [m*pos.share.double(),pos.mobile.double(),neg.mobile.double(),sorted_mass,first]
    for v in cases:
        if ((v< -2.e-6)|(v>m+2.e-6)).any() or (v.sum(1,keepdim=True)-amount).abs().max()>3.e-6:
            raise ValueError('Unbalanced ray')
    return pos,cases


def measure(plan,cases,y):
    """All scores have units of mass assigned to the correct true category."""
    m = plan.mass.double()
    n = len(y)
    seen = y<17
    mobile = f.labels.movable(y)
    ids = y.long().clamp(max=17)
    per_class = torch.zeros(n,18,dtype=m.dtype).scatter_add_(1,ids,m)
    truth = per_class[:,:17]
    denom = truth.sum(1)
    supplied = plan.classes.double()*m.sum(1,keepdim=True)
    upper = torch.minimum(supplied,truth).sum(1)
    cond = torch.nn.functional.pad(plan.contrast.abs().double(),(0,1)).gather(1,ids)
    budget = m.sum(1,keepdim=True)*plan.share.double()
    left = fill(m*mobile,budget,cond)
    right = fill(m*seen*(~mobile),m.sum(1,keepdim=True)-budget,cond)
    binary = ((left+right)*cond).sum(1)
    measured = [(torch.where(mobile,v,m-v)*cond).sum(1) for v in cases]
    values = torch.stack([*measured,binary,upper],1)
    independent = (plan.classes.double()*truth).sum(1)
    torch.testing.assert_close(values[:,0],independent,atol=5.e-7,rtol=1.e-5)
    if ((values[:,:len(cases)].amax(1)>binary+3.e-6)|(binary>upper+3.e-6)|(upper>denom+3.e-6)).any():
        raise ValueError('Incorrect bound')
    return values,denom


def strata(y):
    any_obs = (y<17).any(1)
    upper = y.long().masked_fill(y==255,-1).amax(1)
    lower = y.amin(1).long()
    mix = (upper>lower)&any_obs
    mobile = f.labels.movable(y)
    between = mobile.any(1)&((y<17)&~mobile).any(1)
    vru = ((y==2)|(y==6)|(y==7)).any(1)
    yield 'all',any_obs
    yield 'one_class',any_obs&~mix
    yield 'multiple',mix
    yield 'within',mix&~between
    yield 'within_static',mix&~mobile.any(1)
    yield 'within_mobile',mix&~between&mobile.any(1)
    yield 'between',between
    yield 'vru',vru
    yield 'vru_within',mix&~between&vru
    yield 'vru_between',between&vru
    for k in (2,4,6,7,9,11,13,15,16):
        yield 'has_'+str(k),(y==k).any(1)


def analyze(z,a,p,valid,y):
    plan,cases = allocate(p,valid,z,a)
    wrong = prev.logit.wrong
    shifted = wrong(z)
    displaced = a.view(6,16,44,88).roll(22,2).reshape_as(a)
    other = ownership.assign(p,valid,displaced.sigmoid(),shifted)
    score,mass = measure(plan,cases,y)
    wrong_score,wrong_mass = measure(other,[other.mass.double()*other.share.double(),other.mobile.double()],y)
    torch.testing.assert_close(wrong_mass,mass)
    travel = .5*plan.delta.abs().sum(1)
    share = plan.share.flatten()
    hits = (y<17).sum(1)
    raw = torch.stack([mass,plan.mass.sum(1),hits,travel,share,*score.T,*wrong_score.T],1)
    return [(key,int(mask.sum()),raw[mask].sum(0).numpy()) for key,mask in strata(y)]


def totals(values,folds):
    names = ['observed','available','visits','moved','share',*NAMES,
             'wrong_independent','wrong_paired','wrong_binary_upper','wrong_class_upper']
    rows = []
    for label,sel in [('all',folds>=0)]+[('log'+str(k),folds==k) for k in range(4)]:
        for i,(key,_,_) in enumerate(values[0]):
            selected = [frame[i] for flag,frame in zip(sel,values) if flag]
            n = sum(v[1] for v in selected)
            raw = np.stack([v[2] for v in selected]).sum(0)
            assert len(names)==len(raw)
            r = dict(zip(names,raw))
            pct = {k:100.*r[k]/max(r['observed'],1.e-30) for k in names[5:]}
            row = dict(split=label,group=key,n=n,observed=r['observed'],available=r['available'],
                       visits=int(r['visits']),moved_fraction=100.*r['moved']/max(1.e-30,r['available']),
                       foreground_fraction=100.*r['share']/max(n,1),**pct)
            rows.append(row)
            if label=='all' and key in ('all','within','between','vru'):
                print(key,n,*[round(row[k],4) for k in NAMES])
    return rows


@torch.no_grad()
def run(out):
    require(not out.exists(),'New results only')
    torch.set_num_threads(2)
    start = monotonic()
    frames = prev.Frames(0)
    (p,y,valid),_ = f.labels.load(frames.data)
    values = [None]*len(p)
    weights = {}
    for fold in range(4):
        ids,hold = x.outer.split(frames.data,frames.folds,fold)
        prior = prev.trained.load('center',fold,ids,hold,device='cpu')
        weights[fold] = dict(train=ids,hold=hold)
        for j in hold:
            z,a = prior.rows(x.o.flatten(frames.x[j]),frames.d[j])
            require(values[j] is None and (valid[j]|(y[j]==255)).all(),'Wrong visibility')
            values[j] = analyze(z,a,p[j],valid[j],y[j])
        print('fold',fold,round(monotonic()-start,2),flush=True)
    rows = totals(values,frames.folds)
    by_group = {r['group']:r for r in rows if r['split']=='all'}
    for left,right in [('one_class','multiple'),('within','between')]:
        total = by_group['all' if left=='one_class' else 'multiple']
        for key in ['n','visits','observed','available']:
            np.testing.assert_allclose(by_group[left][key]+by_group[right][key],total[key],rtol=1.e-10)
    out.mkdir(parents=True)
    prev.utils.write(out/'scores.csv',rows)
    np.savez_compressed(out/'rows.npz',data=np.array([[v[2] for v in frame] for frame in values]),
                        n=np.array([[v[1] for v in frame] for frame in values]),group=[v[0] for v in values[0]],
                        folds=frames.folds,tokens=frames.data.geometry['tokens'])
    sources = {**prev.inputs(),**{str(path):digest(path) for path in
               [Path(__file__),Path(ownership.__file__),Path(f.labels.__file__)]}}
    report = dict(verification=weights,inputs=sources,seconds=monotonic()-start,
                  outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT)
    run(parser.parse_args().out)
