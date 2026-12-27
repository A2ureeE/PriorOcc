"""Recheck original controls, temporal pairs and directional budgets of v202."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v202 as model
from tools.eval import report_v174 as earlier

stats,MODES = model.stats,model.MODES
TRACK = model.TRACK
GLOBAL = (*earlier.GLOBAL,'road','other_flat','sidewalk','terrain')
SCENES = earlier.SCENES
FIELDS = tuple(key+'_'+name for key in MODES[1:] for name in model.ACCOUNT)


def verified(path):
    p = path/'run.json'
    info = json.loads(p.read_text())
    if (info['threads']!=1 or set(info['training'])&set(info['held'])
        or any(stats.digest(Path(q))!=v for q,v in info['inputs'].items())
        or any(stats.digest(path/q)!=v for q,v in info['outputs'].items())):
        raise ValueError('Invalid split, archive or replay')
    return info


def frame(r):
    return r['scene'],int(r['anchor']),int(r['step'])


def load(source,reference,fold,seed):
    info = verified(source)
    if info['fold']!=fold or info['seed']!=seed or set(info['held'])!=set(model.m.FOLDS[fold]):
        raise ValueError('Wrong held-out student')
    cm,ref = model.outer.reference(reference)
    hist = defaultdict(dict)
    for r in stats.read(source/'counts.csv.gz'):
        s,i,k = f = frame(r)
        arm = r['method']
        if s not in info['held'] or i not in info['anchors'] or k not in (1,2) or arm in hist[f]:
            raise ValueError('Mismatch in scored frames')
        x = np.array([int(r[q]) for q in stats.CM]).reshape(18,18)
        if x.min()<0 or (arm in ('short','still') and not np.array_equal(x,cm.pop((i,k,arm)))):
            raise ValueError('Original class counts differ')
        hist[f][arm] = x
    if cm or len(hist)*2!=info['original_confusions']:
        raise ValueError('Missing or extra controls')
    for data in hist.values():
        if set(data)!=set(MODES) or any(not np.array_equal(c.sum(1),data['still'].sum(1)) for c in data.values()):
            raise ValueError('Different evaluation masks')
    boxes = []
    for r in stats.read(source/'tracks.csv.gz'):
        s,i,k = key = frame(r)
        baseline = ref.pop((i,k,r['track']))
        if key not in hist or any(r[q]!=baseline[q] for q in TRACK):
            raise ValueError('Track identity changed')
        out = {q:r[q] if q in ('scene','track','status') else int(r[q]) for q in TRACK}
        values = np.array([[int(r[arm+'_hit']),int(r[arm+'_stale'])] for arm in MODES])
        if values.min()<0 or (values[:,0]>out['entered']+out['target']).any() or (values[:,1]>out['vacated']).any():
            raise ValueError('Invalid position counts')
        for j,name in enumerate(('still','short_forward')):
            if not np.array_equal(values[j],[int(baseline[name+'_'+q]) for q in ('hit','stale')]):
                raise ValueError('Original trajectory score changed')
        boxes.append(dict(out,values=values))
    if ref or len(boxes)!=info['original_tracks']:
        raise ValueError('Missing or extra tracks')
    cost = list(stats.read(source/'timing.csv'))
    if len(cost)!=len(hist) or {frame(r) for r in cost}!=set(hist):
        raise ValueError('Missing timing or mass information')
    for r in cost:
        def quantity(arm):
            return np.array([float(r[arm+'_'+f]) for f in model.ACCOUNT])
        for keys in (('joint','reverse','unsigned'),('short_b','short_b_reverse','short_b_unsigned')):
            x = np.stack([quantity(a) for a in keys])
            if (x<0).any() or not np.allclose(x[:,:2],x[:1,:2],rtol=1.e-5,atol=1.e-5):
                raise ValueError('Unmatched transfer controls')
        if not np.isclose(quantity('split')[:2].sum(),quantity('whole')[0],rtol=1.e-5,atol=1.e-5):
            raise ValueError('Mismatched split')
    return hist,boxes,cost


def collect(hist,boxes):
    total,motion = {},{}
    for k in (1,2):
        for scope,keep in stats.scopes(SCENES):
            rows = [v for (s,_,h),v in hist.items() if h==k and s in keep]
            for arm in MODES:
                x = sum(r[arm] for r in rows)
                union = x.sum(1)+x.sum(0)-np.diag(x)
                surface = (100*np.diag(x)/np.maximum(1,union))[11:15]
                total[k*.5,scope,arm] = (len(rows),int(x.sum())),np.r_[earlier.global_scores(x),surface]
        for c,moving in product((4,7),(True,False)):
            selected = [r for r in boxes if r['step']==k and r['cls']==c and bool(r['entered'])==moving]
            values = np.stack([r['values'] for r in selected])
            h = values[:,:,0]/np.array([r['entered']+r['target'] for r in selected])[:,None]
            if moving:
                stale = values[:,:,1]/np.array([r['vacated'] for r in selected])[:,None]
                outcome = np.stack([h,stale,h*(1-stale)],2)
                metrics = ('entered','vacated','joint')
            else:
                outcome,metrics = h[:,:,None],('static',)
            for (scope,weight),(info,data) in stats.balance(selected,outcome,SCENES).items():
                for arm,z in zip(MODES,data):
                    for key,v in zip(metrics,z):
                        motion[k*.5,c,scope,weight,arm,key] = info,np.array([100*v])
    return total,motion


def budgets(cost,seed):
    for k in (1,2):
        rows = [r for r in cost if int(r['step'])==k]
        for method in MODES[1:]:
            x = np.array([[float(r[method+'_'+name]) for name in model.ACCOUNT] for r in rows])
            yield (seed,k*.5,method,len(rows),*x.sum(0))


def run(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    totals,groups,account,times = {},{},[],[]
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,earlier.__file__)}
    support,ids = None,None
    for seed in (0,1):
        hist,tracks,timing = {},[],[]
        for name in model.m.FOLDS:
            source = root/'held'/f'{name}_{seed}'
            reference = root.parent/'v174'/'full'/f'{name}_{seed}'
            data,events,clock = load(source,reference,name,seed)
            hist.update(data)
            tracks.extend(events)
            timing.extend(clock)
            inputs[str(source/'run.json')] = stats.digest(source/'run.json')
        if Counter(h for _,_,h in hist)!=Counter({1:206,2:206}):
            raise ValueError('Unexpected temporal coverage')
        observed = {key:x['still'].sum(1).tolist() for key,x in hist.items()}
        identity = [tuple(r[q] for q in TRACK) for r in tracks]
        if not seed:
            support,ids = observed,identity
        if support!=observed or ids!=identity or len(set(ids))!=len(ids):
            raise ValueError('Dependent support shift')
        totals[seed],groups[seed] = collect(hist,tracks)
        account.extend(budgets(timing,seed))
        times.extend(timing)
    out.mkdir(parents=True)
    header = ('seed','seconds','scope','method','frames','voxels',*GLOBAL)
    metrics = list(earlier.rows(totals))
    stats.write(out/'metrics.csv.gz',header,metrics)
    stats.write(out/'overall.csv',header,(r for r in metrics if r[2]=='all'))
    fields = ('seed','seconds','class','scope','weight','method','metric','scenes','tracks',
              'observations','target','entered','vacated','percent')
    events = list(earlier.rows(groups))
    stats.write(out/'regions.csv.gz',fields,events)
    stats.write(out/'motion.csv',fields,(r for r in events if r[0]=='avg' and r[3]=='all'))
    stats.write(out/'budgets.csv',('seed','seconds','method','windows',*model.ACCOUNT),account)
    timing = {k:{'median':float(np.median([float(r[k]) for r in times])),
                 'mean':float(np.mean([float(r[k]) for r in times])),
                 'maximum':float(np.max([float(r[k]) for r in times]))} for k in model.COST}
    meta = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                matched_track_windows=2*len(ids),matched_confusions=2*len(times),timing=timing)
    (out/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('verified',len(times),'windows',2*len(ids),'trajectory rows',len(metrics),'score groups')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202'))
    run(cli.parse_args().root)
