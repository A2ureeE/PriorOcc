"""Log-held-out paired role ordering. No image head, mask lookup or label at prediction."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import support_v225 as src

require = src.require
PENALTY = .01


def pairs(m,s,p):
    """All opposite-role pairs. Each mixed ray contributes one unit of training weight."""
    a,b = m.sum(1),s.sum(1)
    require((a*b>0).all() and not (m&s).any(),'Expected two disjoint, supported roles')
    n = a*b
    r = np.repeat(np.arange(len(n)),n)
    i = np.arange(len(r))-(np.cumsum(n)-n)[r]
    dm = np.nonzero(m)[1][(np.cumsum(a)-a)[r]+i//b[r]]
    ds = np.nonzero(s)[1][(np.cumsum(b)-b)[r]+i%b[r]]
    w = np.sqrt(p[r,dm].astype(float)*p[r,ds])
    total = np.bincount(r,w,minlength=len(n))
    q = np.divide(w,total[r],out=1./n[r],where=total[r]>0)
    return r,np.minimum(dm,ds),np.maximum(dm,ds),np.sign(ds-dm),q


def design(p,v,height,ids,r,lo,hi):
    """Score differences divided by positive bin separation, independent of which role wins."""
    cam,row,col = ids//704,ids//44%16,ids%44
    require((lo<hi).all() and v[r,lo].all() and v[r,hi].all(),'Invalid depth query')
    ctx = np.column_stack((np.ones(len(ids)),np.eye(6)[cam,1:],np.eye(16)[row,1:],
                           col,np.abs(col-21.5),v.sum(1),height[:,0],height[:,1]-height[:,0]))
    gap = hi-lo
    def diff(x):
        return (x[r,lo]-x[r,hi])/gap
    d = np.arange(p.shape[1])*.5+1.
    geo = [ctx[r],(d[lo]+d[hi]),diff(height)]
    for cut in (5.,10.,20.,30.):
        spline = np.maximum(d-cut,0.)
        geo.append((spline[lo]-spline[hi])/gap)
    for z in (-.4,0.,.4,.8,1.2,1.6,2.):
        geo.extend((diff((height>z).astype(np.float32)),diff(np.maximum(height-z,0.))))
    geo = np.column_stack(geo)
    local = np.log1p(p*88.)
    pooled = local.reshape(len(ids),11,8).mean(-1)
    fine = [pooled[r],p.argmax(1)[r],(p*v).sum(1)[r],diff(p),diff(np.sqrt(p)),diff(local),
            diff(src.shift(local,-1)),diff(src.shift(local,1)),diff(local.cumsum(1))]
    return np.column_stack((geo,*fine)).astype(np.float32),geo.shape[1]


def fit(moments,holdout,width):
    others = [m for log,m in moments.items() if log!=holdout]
    require(holdout in moments and len(others)>0,'Missing holdout')
    a = sum(m[0] for m in others)[:width,:width].copy()
    b = sum(m[1] for m in others)[:width].copy()
    variance = np.maximum(a.diagonal()-a[0]**2/a[0,0],0.)
    penalty = PENALTY*np.maximum(variance,a[0,0]*1.e-8)
    penalty[0] = 0.
    a += np.diag(penalty)
    return np.linalg.solve(a,b)


def score(y,w,outputs):
    truth = y>0
    den = [w.sum(),w[truth].sum(),w[~truth].sum()]
    require(min(den)>0,'Cannot estimate both directions')
    for name,pred in outputs.items():
        wins = .5+.5*np.sign(pred*y)
        near = (wins[truth]*w[truth]).sum()/den[1]
        far = (wins[~truth]*w[~truth]).sum()/den[2]
        yield dict(model=name,weight=den[0],near_pct=100.*den[1]/den[0],
                   accuracy=100.*(wins*w).sum()/den[0],near=100.*near,far=100.*far,
                   balanced=50.*(near+far))


def main(root,out):
    require(not out.exists(),'Use fresh output')
    data = src.inputs(root)
    folds = data.identity['fold']
    scene_names = sorted(folds)
    moments,records = {},[]
    ray_count = 0
    for t,scene in enumerate(data.table['scenes']):
        xyz,_,p,y,v = src.frame(data,t)
        m,s,mix = src.role(y)
        ids = np.flatnonzero(mix)
        if not len(ids):
            continue
        m,s,p,v = (a[ids] for a in (m,s,p,v))
        height = src.target.o.flatten(xyz[...,2]).numpy()[ids]
        r,lo,hi,sign,q = pairs(m,s,p)
        x,ng = design(p,v,height,ids,r,lo,hi)
        z = x.astype(np.float64)
        fold = folds[scene]
        if fold not in moments:
            moments[fold] = [np.zeros((z.shape[1],)*2),np.zeros(z.shape[1])]
        moments[fold][0] += z.T@(q[:,None]*z)
        moments[fold][1] += z.T@(q*sign)
        a,b = src.masses(p,m,s)
        records.append((x,sign,q,q*np.minimum(a,b)[r],p[r,lo]-p[r,hi],
                        np.full(len(r),scene_names.index(scene),np.int8)))
        ray_count += len(ids)
        if (t+1)%50==0:
            print(t+1,ray_count,flush=True)
    require(ray_count==data.target['totals']['mobile_static'],'Changed mixed rays')
    y,q,minor,diff,sceneid = (np.concatenate([row[k] for row in records]) for k in range(1,6))
    logid = np.array([folds[s] for s in scene_names])[sceneid]
    require(np.isclose(q.sum(),ray_count) and np.isclose(minor.sum(),
            data.target['totals']['minority_observed_mass'],rtol=2.e-6),'Inconsistent pair weights')
    decisions = dict(independent=np.zeros_like(y),near=np.ones_like(y),peak=diff)
    for key,width in [('geometry',ng),('geometry_depth',records[0][0].shape[1])]:
        models = {f:fit(moments,f,width) for f in moments}
        decisions[key] = np.concatenate([z[:,:width]@models[folds[scene_names[ids[0]]]]
                                         for z,_,_,_,_,ids in records])
    splits = dict(total=np.ones(len(y),bool))
    splits.update({'log'+str(k):logid==k for k in sorted(moments)})
    splits.update({s:sceneid==i for i,s in enumerate(scene_names)})
    results = []
    for split,k in splits.items():
        for tag,w in [('ray',q),('minority',minor)]:
            rows = score(y[k],w[k],{key:value[k] for key,value in decisions.items()})
            results.extend(dict(split=split,weighting=tag,**row) for row in rows)
    out.mkdir(parents=True)
    src.save(out/'order.csv',results)
    files = [Path(__file__),Path(src.__file__),Path(src.target.__file__),out/'order.csv']
    meta = dict(identity=data.identity,frames=len(data.y),rays=ray_count,pairs=len(y),
                geometry_features=ng,probability_features=width-ng,penalty=PENALTY,
                sha256={f.name:src.digest(f) for f in files})
    (out/'summary.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    print(ray_count,len(y),[(r['weighting'],r['model'],round(r['accuracy'],2),round(r['balanced'],2))
                            for r in results if r['split']=='total'])


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    main(args.root,args.out)
