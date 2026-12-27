"""Only after inference, measure coverage and trajectory error on true objects."""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import sequence_v279 as flow, witness_v271 as vru, measure_v266 as car
require,digest = flow.require,flow.digest
OUT = Path('experiment_reports/v279_error')
NAMES = ['still','old_car']+[k+'_'+a for k in flow.CUES for a in ('oracle',*flow.ARMS)]


def gather(x,locations,truth,seconds,c):
    owner = x['owner'].ravel()[locations//16]
    views = np.pad(x['flow'],((0,0),(0,1),(0,0)))[:,owner,:]
    known = owner>=0
    same = np.pad(x['kind'],(0,1),constant_values=-1)[owner]==c
    oracle = np.zeros((len(owner),2),float)
    reached = np.zeros(len(owner),bool)
    for j in np.unique(owner[known]):
        select = x['possible'][x['source']==j]
        options = np.concatenate([np.zeros((1,2)),select])
        error = np.linalg.norm(options*seconds-truth,axis=1)
        oracle[owner==j] = options[np.argmin(error)]
        reached[owner==j] = len(select)>0
    return np.concatenate([oracle[None],views]),np.array([known.mean(),same.mean(),reached.mean()])


def combine(records,scope):
    output = []
    for (step,c,kind),entries in sorted(records.items()):
        for method,values in zip(flow.CUES,car.aggregate(entries,scope)):
            output.append(dict(step=step,cls=c,kind=kind,scope=scope,cue=method,support=values[0],
                               same=values[1],paired=values[2],pairs=len(entries),
                               tracks=len(set(r['track'] for r,_ in entries))))
    return output


def main(args):
    require(not args.out.exists(),'New analysis only')
    motions = flow.read('train')
    old = car.predict.read('train')
    records,cols = car.sites.read('train')
    witness,points = vru.read()
    results = defaultdict(list)
    coverage = defaultdict(list)
    for j in sorted(set(witness)|set(records)):
        actions = flow.load('train',j,motions)
        ref = car.predict.load('train',old,j)['base'].reshape(-1,2)
        for r in [*witness.get(j,[]),*[u for u in records.get(j,[]) if u['cls']==4]]:
            c = r['cls']
            if c==4:
                source = car.sites.section(r,'source',cols)
            else:
                start,n = r['source']
                source = points[start:start+n]
            truth = np.array([r['dx'],r['dy']])
            step = r['step']
            trial = [gather(actions[mode],source,truth,step*.5,c) for mode in flow.CUES]
            baseline = ref[source//16]
            values = np.concatenate([np.stack([np.zeros_like(baseline),baseline]),*[v[0] for v in trial]])
            obs = car.metrics(values,truth,step*.5)
            cov = np.stack([v[1] for v in trial])
            require(len(values)==len(NAMES) and np.all(obs[2::1+len(flow.ARMS),1]>-1.e-7),
                    'No static option or mislabeled decision')
            key = step,c,r['kind']
            results[key].append((r,obs))
            coverage[key].append((r,cov))
    tables = car.tables(results,NAMES)
    stats = combine(coverage,'track')+combine(coverage,'scene')
    args.out.mkdir(parents=True)
    car.report.write(args.out/'scores.csv',tables)
    car.report.write(args.out/'support.csv',stats)
    files = [Path(x.__file__) for x in (flow,car,car.sites,car.predict,vru)]
    files += [Path(__file__),flow.OUT/'train.json',vru.OUT/'checks.json',car.predict.OUT/'train.json',car.sites.OUT]
    record = dict(sources={str(f):digest(f) for f in files},comparisons=len(tables),
                  outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(len(tables),'comparisons')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
