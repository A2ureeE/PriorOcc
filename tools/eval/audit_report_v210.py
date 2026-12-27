"""Check height partitions, exact standalone parity, and motion identities."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import inspect_v210 as audit
from tools.eval import report_v210 as report

stats,arms = audit.stats,audit.ARMS
scenes = report.v174.SCENES
FIELDS = ('hit','stale','joint','floor','clear','floor_clear','triple')
PARTS = ('car_low_known','car_low_other','car_higher','ground_below','ground_other','air','other')
CHANGES = ('support','hit','corrected','damaged','car','surface','empty','car_to_floor',
           'floor_to_car','car_to_empty','empty_to_car','surface_to_empty','empty_to_surface','changed')


def validate(block,counts):
    if set(block)!=set(arms):
        raise ValueError('Missing height variant')
    ref = block['frozen']
    for name,v in block.items():
        n = int(v[0])
        if (n!=ref[0] or n<1 or (v<0).any() or (v>n).any() or v[4:7].sum()>n
            or v[2]-v[3]!=v[1]-ref[1] or v[2]+v[3]>v[-1] or v[7:-1].sum()>v[-1]
            or (name=='frozen' and v[-1])):
            raise ValueError('Incoherent height support or transition')
        counts[name] += v


def read(root,fold,seed):
    path = root/'audit'/f'{fold}_{seed}'
    meta = report.old.verified(path)
    if (meta['seed']!=seed or meta['fold']!=fold or set(meta['held'])!=set(audit.m.FOLDS[fold])
        or meta['matched_patches']!=len(meta['anchors'])*3):
        raise ValueError('Wrong fold')
    source = root/'held'/path.name
    baseline = audit.original(source)
    hist = defaultdict(dict)
    for r in stats.read(path/'counts.csv.gz'):
        key = report.old.frame(r)
        name = r['method']
        x = np.asarray([int(r[q]) for q in stats.CM]).reshape(18,18)
        cost = np.asarray([float(r[q]) for q in ('a','b')])
        if (key[0] not in meta['held'] or key[1] not in meta['anchors'] or
            key[2] not in (1,2) or name not in arms or name in hist[key] or x.min()<0
            or (cost<0).any() or not np.isfinite(cost).all() or (key[2]==2 and cost[1]!=0.)):
            raise ValueError('Invalid replay')
        if name in ('frozen','cover') and not np.array_equal(x,baseline.pop((*key,name))):
            raise ValueError('Reference labels changed')
        hist[key][name] = x,cost
    if baseline or len(hist)*2!=meta['matched_confusions']:
        raise ValueError('Incomplete parity check')
    for data in hist.values():
        if set(data)!=set(arms) or any(not np.array_equal(x.sum(1),data['cover'][0].sum(1)) for x,_ in data.values()):
            raise ValueError('Visible truth changed')
        if any(not np.array_equal(data[n][1],data['cover'][1]) for n in ('local','empty_source')):
            raise ValueError('Mismatched coverage budget')
    levels = defaultdict(dict)
    for r in stats.read(path/'layers.csv.gz'):
        key = r['scene'],int(r['step']),r['layer']
        if r['scene'] not in meta['held'] or r['method'] in levels[key] or key[1] not in (1,2):
            raise ValueError('Unknown height record')
        levels[key][r['method']] = np.array([int(r[f]) for f in CHANGES])
    for s,k in product(meta['held'],(1,2)):
        selected = [v for (q,i,h),v in hist.items() if s==q and h==k]
        total = defaultdict(lambda:np.zeros(len(CHANGES),dtype=np.int64))
        for (q,h,layer),values in levels.items():
            if q==s and h==k:
                validate(values,total if layer in PARTS else defaultdict(lambda:np.zeros(len(CHANGES))))
        for name in arms:
            cm = sum(r[name][0] for r in selected)
            stats_expected = (cm.sum(),cm.trace(),cm[:,4].sum(),cm[:,11:15].sum(),cm[:,17].sum())
            if not np.array_equal(total[name][[0,1,4,5,6]],stats_expected):
                raise ValueError('Height strata do not partition the full grid')
    tracks = []
    original = {(r['scene'],int(r['anchor']),int(r['step']),r['track']):r
                for r in stats.read(source/'tracks.csv.gz') if r['cls']=='4'}
    for r in stats.read(path/'tracks.csv.gz'):
        key = (*report.old.frame(r),r['track'])
        q = {f:(r[f] if f in ('scene','track','kind') else int(r[f])) for f in audit.EVENT}
        x = np.array([[int(r[name+'_'+f]) for f in audit.MEASURE] for name in arms])
        y = original.pop(key)
        if (q['kind']!=y['status'] or (x<0).any() or not np.array_equal(
            x[:2,:2],[[int(y[a+'_'+b]) for b in ('hit','stale')] for a in arms[:2]])
            or (x[:,0]>q['entered']+q['target']).any() or (x[:,1]>q['vacated']).any()
            or (x[:,2:]>q['columns']).any() or (x[:,4]>np.minimum(x[:,2],x[:,3])).any()):
            raise ValueError('Vehicle support or frozen reference changed')
        tracks.append(dict(q,values=x))
    if original or len(tracks)!=meta['tracks']:
        raise ValueError('Missing cars')
    return hist,levels,tracks


def collect(hist,levels,tracks):
    pooled,part,regions = {},{},{}
    for k in (1,2):
        for scope,include in stats.scopes(scenes):
            active = [key for key in hist if key[0] in include and key[2]==k]
            candidates = {name for s,h,name in levels if s in include and h==k}
            for name in arms:
                cm = sum(hist[q][name][0] for q in active)
                spent = sum(hist[q][name][1] for q in active)
                pooled[k*.5,scope,name] = (len(active),int(cm.sum())),np.r_[report.labels(cm),spent]
                for layer in candidates:
                    counts = sum(levels[s,k,layer][name] for s in include if (s,k,layer) in levels)
                    part[k*.5,scope,layer,name] = (),counts
        for kind in ('moving','parked','stopped','joint'):
            rows = [r for r in tracks if r['step']==k and (r['kind']==kind or
                   (kind=='joint' and r['kind']=='moving' and r['columns']))]
            if not rows:
                continue
            x = np.stack([r['values'] for r in rows])
            y = lambda f:np.array([r[f] for r in rows])[:,None]
            hit = x[:,:,0]/(y('target')+y('entered'))
            cols = ['hit']
            fields = [hit]
            if kind in ('moving','joint'):
                stale = x[:,:,1]/y('vacated')
                cols.extend(['stale','joint'])
                fields.extend((stale,hit*(1-stale)))
            if kind=='joint':
                g,b,both = (x[:,:,j]/y('columns') for j in (2,3,4))
                cols.extend(['floor','clear','floor_clear','triple'])
                fields.extend((g,b,both,hit*both))
                rows = [dict(r,target=r['columns']) for r in rows]
            for (scope,weight),(info,data) in stats.balance(rows,np.stack(fields,2),scenes).items():
                for arm,values in zip(arms,data):
                    for field,v in zip(cols,values):
                        regions[k*.5,scope,weight,kind,arm,field] = info,np.asarray([100*v])
    return pooled,part,regions


def run(root):
    out = root/'audit_summary'
    if out.exists():
        raise FileExistsError(out)
    if tuple(audit.COUNTS)!=CHANGES:
        raise ValueError('Transition fields have changed')
    files = [Path(__file__),Path(report.__file__),Path(audit.__file__),root/'summary'/'checks.json']
    reports = []
    ref = None
    for seed in (0,1):
        hist,levels,rows = {},{},[]
        for fold in audit.m.FOLDS:
            a,b,c = read(root,fold,seed)
            hist.update(a)
            levels.update(b)
            rows.extend(c)
            files.append(root/'audit'/f'{fold}_{seed}'/'run.json')
        ids = [tuple(r[k] for k in audit.EVENT) for r in rows]
        base = {key:values['frozen'][0].sum(1).tolist() for key,values in hist.items()}
        if (Counter(h for _,_,h in hist)!=Counter({1:206,2:206}) or len(set(ids))!=len(ids)
            or (seed and ref!=(ids,base))):
            raise ValueError('Mismatched replays')
        ref = ids,base
        reports.append(collect(hist,levels,rows))
    metrics,layers,regions = (list(report.v174.rows([rep[j] for rep in reports])) for j in range(3))
    joint = {(r['seconds'],r['weight'],r['method']):float(r['triple'])
             for r in stats.read(root/'summary'/'joint.csv') if r['method'] in ('frozen','cover')}
    for r in regions:
        if (r[0]=='avg' and r[2]=='all' and r[4]=='joint' and r[5] in ('frozen','cover')
            and r[6]=='triple'):
            if abs(joint.pop((str(r[1]),r[3],r[5]))-r[-1])>1.e-7:
                raise ValueError('Joint event score changed')
    if joint:
        raise ValueError('Missing joint scores')
    out.mkdir(parents=True)
    title = ('seed','seconds','scope','method','frames','voxels',*report.GLOBAL,'a','b')
    stats.write(out/'metrics.csv.gz',title,metrics)
    stats.write(out/'overall.csv',title,(r for r in metrics if r[2]=='all'))
    names = ('seed','seconds','scope','layer','method',*CHANGES)
    stats.write(out/'layers.csv.gz',names,layers)
    stats.write(out/'transition.csv',names,(r for r in layers if r[0]=='avg' and r[2]=='all'))
    fields = ('seed','seconds','scope','weight','kind','method','metric','scenes','tracks',
              'observations','target_or_columns','entered','vacated','percent')
    stats.write(out/'regions.csv.gz',fields,regions)
    stats.write(out/'motion.csv',fields,(r for r in regions if r[0]=='avg' and r[2]=='all'))
    result = dict(inputs={str(path):stats.digest(path) for path in files},
                  outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                  verified_patches=206*3*2,verified_controls=206*2*2*2,car_observations_per_seed=len(ids))
    (out/'checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('matched',result['verified_patches'],'patches',len(ids),'car observations per seed')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v210'))
    run(cli.parse_args().root)
