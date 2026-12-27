"""Verify the frozen v202 policy on the two pre-existing six-view RGB students."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import reflect_v202 as model
from tools.eval import report_reflect_v174 as earlier

stats,ARMS = model.stats,model.ARMS
HEAD = (*earlier.full.GLOBAL,'road','other_flat','sidewalk','terrain')
PAIR = ('entered','occupied_entered','vacated','occupied_old_car','joint')
STATIC = ('static','occupied_static')


def verified(path):
    info = json.loads((path/'run.json').read_text())
    if (info['threads']!=1 or info['windows']!=276 or
        any(stats.digest(Path(p))!=h for p,h in info['inputs'].items()) or
        any(stats.digest(path/p)!=h for p,h in info['outputs'].items())):
        raise ValueError('Changed camera stream or scoring result')
    return info


def matrices(path,seed,original,meta):
    data,_,_ = model.replay.source_counts(original,seed,meta['checkpoint'])
    controls = {(s,i,k):cm for (s,i,t,k,m),cm in data.items() if m=='still' and t==i+k}
    sets = defaultdict(dict)
    for row in stats.read(path/'counts.csv.gz'):
        key = row['scene'],int(row['anchor']),int(row['step'])
        s,i,k = key
        name = row['method']
        if name in sets[key] or k not in (1,2) or key not in controls:
            raise ValueError('Unknown or duplicate prediction')
        x = np.array([int(row[q]) for q in stats.CM]).reshape(18,18)
        if x.min()<0 or not np.array_equal(x.sum(1),controls[key].sum(1)):
            raise ValueError('Different labels')
        if name in ('still','short') and not np.array_equal(x,data[s,i,i+k,k,('still' if name=='still' else 'forward')]):
            raise ValueError('Different original v174 prediction')
        sets[key][name] = x
    if len(sets)!=276 or Counter(k for _,_,k in controls)!=stats.COVERAGE:
        raise ValueError('Missing predictions')
    for key,cm in controls.items():
        if key[2] not in (1,2):
            sets[key] = dict.fromkeys(ARMS,cm)
        else:
            items = sets[key]
            if set(items)!=set(ARMS) or not np.array_equal(items['chosen'],items['joint' if key[2]==1 else 'whole']):
                raise ValueError('Different frozen rule')
    output = {}
    for scope,include in stats.scopes(stats.SCENES):
        for arm in ARMS:
            combined,info = [],[]
            for k in range(5):
                selected = [q[arm] for (s,_,h),q in sets.items() if s in include and h==k]
                x = sum(selected)
                union = x.sum(1)+x.sum(0)-np.diag(x)
                floor = (100*np.diag(x)/np.maximum(1,union))[11:15]
                values = np.r_[earlier.full.global_scores(x),floor]
                support = (len(selected),int(x.sum()))
                output[k*.5,scope,arm] = support,values
                if k:
                    combined.append(values)
                    info.append(support)
            output['future',scope,arm] = tuple(map(sum,zip(*info))),np.mean(combined,0)
    return output


def track_counts(folder,original,ref,seed,meta):
    raw = earlier.read_values(original/f'seed_{seed}',ref/f'reflect_{seed}')
    def key(r):
        return int(r['anchor']),int(r['step']),r['track']
    reference = {key(q):q for q in raw if q['step'] in (1,2)}
    rows = []
    for r in stats.read(folder/'tracks.csv.gz'):
        control = reference.pop(key(r))
        q = {k:(x if k in ('scene','track','status') else int(x)) for k,x in r.items()}
        if any(q[k]!=control[k] for k in model.prior.IDENTITY):
            raise ValueError('Original v174 identity differs')
        q['alias'] = control.get('alias',False)
        for name,area in product(ARMS,stats.REGIONS):
            prefix = f'{area}_{name}_'
            if not 0<=q[prefix+'hit']<=q[prefix+'occupied']<=q[area]:
                raise ValueError('Invalid visibility or class count')
            for field in ('hit','occupied'):
                if name in ('still','short'):
                    prior = 'still' if name=='still' else 'forward'
                    if q[prefix+field]!=control[f'{area}_{prior}_{field}']:
                        raise ValueError('Original trajectory prediction differs')
                if name=='chosen':
                    prior = 'joint' if q['step']==1 else 'whole'
                    if q[prefix+field]!=q[f'{area}_{prior}_{field}']:
                        raise ValueError('Different anchor selection')
        rows.append(q)
    if reference or len(rows)!=meta['records']:
        raise ValueError('Missing active horizon event')
    return rows


def regions(rows):
    totals = {}
    for k,c,moving in product((1,2),(4,7),(True,False)):
        chosen = [r for r in rows if r['step']==k and r['cls']==c and
                  (stats.paired(r) if moving else r['static'])]
        if not chosen:
            continue
        x = np.array([[earlier.regions(r,arm,moving) for arm in ARMS] for r in chosen])
        for (scope,weight),(info,values) in stats.balance(chosen,x).items():
            for arm,z in zip(ARMS,values):
                for name,v in zip(PAIR if moving else STATIC,z):
                    totals[k*.5,c,scope,weight,arm,name] = info,np.array([100*v])
    return totals


def times(path,seed):
    items = list(stats.read(path/'timing.csv'))
    seen = set()
    for r in items:
        i,k = int(r['anchor']),int(r['step'])
        if (i,k) in seen or k not in (1,2):
            raise ValueError('Unexpected duplicate timing')
        seen.add((i,k))
        a,b,c,d,x,y = [float(r[name]) for name in model.COST[-6:]]
        if (not np.allclose((a,b),(c,d),rtol=1.e-5,atol=1.e-5)
            or not np.isclose(a,x+y,rtol=1.e-5,atol=1.e-5) or k==2 and b!=0.):
            raise ValueError('Inconsistent displacement budget')
    if len(items)!=276:
        raise ValueError('Incomplete timing')
    for k in (1,2):
        group = [r for r in items if int(r['step'])==k]
        for field in model.COST:
            values = np.asarray([float(r[field]) for r in group])
            yield seed,k*.5,field,len(group),values.mean(),np.median(values),np.percentile(values,90),values.sum()


def run(root,ref,original):
    out = root/'reflect_summary'
    if out.exists():
        raise FileExistsError(out)
    global_data,tracks,clocks = [],[],[]
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,earlier.__file__,ref/'overlap.json')}
    records = 0
    identities = None
    for seed in (0,1):
        path = root/'reflect'/f'seed_{seed}'
        meta = verified(path)
        if meta['seed']!=seed:
            raise ValueError('Wrong checkpoint seed')
        for p in (path/'run.json',ref/f'reflect_{seed}'/'instances.csv.gz'):
            inputs[str(p)] = stats.digest(p)
        global_data.append(matrices(path,seed,original,meta))
        data = track_counts(path,original,ref,seed,meta)
        seen = [tuple(r[q] for q in model.prior.IDENTITY) for r in data]
        if seed and identities!=seen:
            raise ValueError('Event mismatch between seeds')
        identities = seen
        records += len(seen)
        tracks.append(regions(data))
        clocks.extend(times(path,seed))
    metrics = list(earlier.pooled(global_data))
    values = list(earlier.pooled(tracks))
    out.mkdir(parents=True)
    title = ('seed','seconds','scope','method','frames','voxels',*HEAD)
    stats.write(out/'metrics.csv.gz',title,metrics)
    stats.write(out/'overall.csv',title,(r for r in metrics if r[2]=='all'))
    fields = ('seed','seconds','class','scope','weight','method','metric','scenes','tracks',
              'observations','target','entered','vacated','percent')
    stats.write(out/'regions.csv.gz',fields,values)
    stats.write(out/'motion.csv',fields,(r for r in values if r[0]=='avg' and r[3]=='all'))
    stats.write(out/'timing.csv',('seed','seconds','quantity','frames','average','median','p90','total'),clocks)
    info = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
       active_reference_confusions=276*2*2,verified_trajectory_rows=records,
       schedules={'0.0':'still','0.5':'joint','1.0':'whole','1.5':'still','2.0':'still'})
    (out/'checks.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('verified',records,'vehicle and pedestrian windows',len(metrics),'score groups')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202'))
    cli.add_argument('--original',type=Path,default=Path('experiment_reports/v174/reflect'))
    cli.add_argument('--ref',type=Path,default=Path('experiment_reports/v169'))
    opt = cli.parse_args()
    run(opt.root,opt.ref,opt.original)
