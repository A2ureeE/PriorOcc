"""Test transverse velocity estimates at real source columns after prediction."""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import json
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import track_v272 as camera, witness_v271 as cohort, measure_v266 as score
require,digest = camera.require,camera.digest
OUT = Path('experiment_reports/v272_vru')
MODES = ('point','center','cycle','agree','foreground','category','roll','wrong')


def sum_neighbors(ids,x,width):
    out = np.zeros((40000,x.shape[1]))
    np.add.at(out,ids,x)
    if width==1:
        return out
    return cv2.boxFilter(out.reshape(200,200,-1),-1,(width,width),normalize=False,
                         borderType=cv2.BORDER_CONSTANT).reshape(out.shape)


def bounded(flow):
    norm = np.linalg.norm(flow,axis=1,keepdims=True)
    return flow*(31.2/np.maximum(norm,31.2))


def solve(obs,guess,mode):
    """One normalized least-squares step, with the radial prior left unconstrained."""
    if mode not in MODES or obs.ndim!=2 or obs.shape[1]!=13 or guess.shape!=(40000,2):
        raise ValueError('Mismatched motion evidence')
    ids = obs[:,0].astype(int)
    n = obs[:,1:3].astype(float)
    correction = n*(obs[:,3:4]-(n*guess[ids]).sum(1,keepdims=True))
    offset = bounded(guess[ids]+correction)-guess[ids]
    weight = obs[:,10].astype(float)
    if mode in ('foreground','category','roll','wrong'):
        weight *= obs[:,6+('foreground','category','roll','wrong').index(mode)]
    # Sum projection residuals in a local aperture. A closed track carries unit
    # trust. One pixel of disagreement in the round trip halves its influence.
    support = weight.copy()
    if mode!='point':
        weight /= 1.+np.square(obs[:,4].astype(float))
    raw = np.column_stack([offset*weight[:,None],weight,support,
                           weight*np.square(offset).sum(1)])
    a = sum_neighbors(ids,raw,1 if mode in ('point','center') else 3)
    v = a[:,:2]/a[:,3:4].clip(min=1.e-10)
    if mode not in ('point','center','cycle'):
        concentration = np.square(a[:,:2]).sum(1)/(a[:,2]*a[:,4]).clip(min=1.e-10)
        v *= concentration.clip(0.,1.)[:,None]
    allowed = np.zeros(40000,bool)
    allowed[ids] = True
    return bounded(guess+v*allowed[:,None])


def estimates(packet):
    seed = packet['seed'].reshape(40000,2)
    zero = np.zeros_like(seed)
    results = {'still':zero,'pair':seed}
    for k,v in [('cold',zero),('warm',seed)]:
        for name in MODES:
            results[k+'_'+name] = solve(packet[k],v,name)
    return results


def table(rows,names):
    result = []
    for (k,c,state),items in sorted(rows.items()):
        group = len(set(x['track'] for x,_ in items))
        for scope in ('track','scene'):
            values = score.aggregate(items,scope)
            for arm,val in zip(names,values):
                result.append(dict(cls=c,step=k,kind=state,scope=scope,model=arm,
                                   tracks=group,pairs=len(items),**dict(zip(score.KEYS,val))))
    return result


def main(args):
    cv2.setNumThreads(1)
    require(not args.out.exists(),'Fresh analysis only')
    frames = camera.read()
    events,sites = cohort.read()
    rows = defaultdict(list)
    details = []
    stats = []
    names = None
    for frame,records in sorted(events.items()):
        values = camera.load(frames,frame)
        fields = estimates(values)
        if names is None:
            names = list(fields)
        require(names==list(fields),'Different models')
        current = np.stack(list(fields.values()))
        require(np.isfinite(current).all() and np.linalg.norm(current,axis=2).max()<31.201,
                'Invalid velocity')
        ij = values['cold'][:,0].astype(int)
        measured = np.zeros(40000,bool)
        measured[ij] = True
        for r in records:
            start,n = r['source']
            points = sites[start:start+n]//16
            truth = np.array([r['dx'],r['dy']])
            v = score.metrics(current[:,points],truth,.5*r['step'])
            for status in ('all',r['kind']):
                rows[(r['step'],r['cls'],status)].append((r,v))
            stats.append(dict(frame=frame,scene=r['scene'],cls=r['cls'],step=r['step'],track=r['track'],
                              kind=r['kind'],n=n,measured=int(measured[points].sum()),travel=r['distance']))
            details.append(v.astype('f'))
    args.out.mkdir(parents=True)
    score.report.write(args.out/'results.csv',table(rows,names))
    score.report.write(args.out/'events.csv',stats)
    np.savez_compressed(args.out/'values.npz',models=np.array(names),values=np.stack(details),cols=score.KEYS)
    files = [Path(__file__),Path(score.__file__),cohort.OUT/'checks.json',camera.OUT]
    info = dict(inputs={str(v):digest(v) for v in files},outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
