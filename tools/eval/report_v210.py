"""Summarize v210 with matched controls, moving and parked cars, and surface pairs."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v210 as run
from tools.eval import report_v190 as ground

old,stats,arms = run.old,run.stats,run.ARMS
v174 = old.earlier
GLOBAL = (*old.GLOBAL,'empty_fp','surface_tp','surface_fp','correct')
BUDGET = ('a_debit','b_debit',*run.CHANGES)


def labels(cm):
    hit = np.diag(cm)
    surface = slice(11,15)
    union = cm.sum(0)+cm.sum(1)-hit
    y = (100*hit/np.maximum(1,union))[surface]
    return np.r_[v174.global_scores(cm),y,cm[17,:17].sum(),hit[surface].sum(),
                 cm[:,surface].sum()-hit[surface].sum(),hit.sum()]


def verify_events(events):
    """Every variant uses the same ground and body sites at a fixed time."""
    seen = defaultdict(dict)
    for r in events:
        key = tuple(r[f] for f in run.GROUND)
        method = r['method']
        n = r['columns']
        if (method not in arms or method in seen[key] or r['kind'] not in run.ground.ground.KINDS or
            r['origin'] not in ('source','same_target') or r['step'] not in (1,2) or n<1 or
            any(not 0<=r[f]<=n for f in run.FLOOR) or
            not max(0,r['hit']+r['body']-n)<=r['joint']<=min(r['hit'],r['body']) or
            r['hit']+r['floor_car']+r['floor_empty']>n or
            r['body_ground']+r['body_car']+(r['body'] if r['kind']=='departed' else 0)>n or
            (r['kind']!='departed' and r['body']!=r['body_car'])):
            raise ValueError('Invalid or duplicate ground event')
        seen[key][method] = r
    for group in seen.values():
        if set(group)!=set(arms):
            raise ValueError('Missing ground event')
        ref = group['frozen']
        for method,r in group.items():
            for metric,correct,damage in (('hit','corrected','damaged'),('joint','new_joint','lost_joint')):
                if (r[metric]-ref[metric]!=r[correct]-r[damage] or
                    r[correct]>min(r[metric],r['columns']-ref[metric]) or
                    r[damage]>min(ref[metric],r['columns']-r[metric]) or
                    (method=='frozen' and (r[correct] or r[damage]))):
                    raise ValueError('Invalid matched surface corrections')


def load(path,ref,fold,seed):
    meta = old.verified(path)
    if (meta['seed']!=seed or meta['fold']!=fold or set(meta['held'])!=set(run.m.FOLDS[fold])):
        raise ValueError('Invalid held-out fold')
    controls,replay = run.original(ref)
    tables = defaultdict(dict)
    for r in stats.read(path/'counts.csv.gz'):
        scene,i,k = key = old.frame(r)
        name = r['method']
        if (scene not in meta['held'] or i not in meta['anchors'] or name in tables[key] or
            k not in (1,2) or name not in arms):
            raise ValueError('Unexpected frame')
        x = np.asarray([int(r[f]) for f in stats.CM],np.int64).reshape(18,18)
        if x.min()<0 or (name in ('still','short','frozen') and not np.array_equal(x,controls.pop((i,k,name)))):
            raise ValueError('Changed initial confusion')
        tables[key][name] = x
    if controls or len(tables)*3!=meta['matched_confusions']:
        raise ValueError('Missing original predictions')
    for values in tables.values():
        if set(values)!=set(arms) or any(not np.array_equal(x.sum(1),values['frozen'].sum(1)) for x in values.values()):
            raise ValueError('Changed visibility or missing method')
    traces = []
    for r in stats.read(path/'tracks.csv.gz'):
        s,i,k = key = old.frame(r)
        original = replay.pop((i,k,r['track']))
        if key not in tables or any(r[f]!=original[f] for f in run.TRACK):
            raise ValueError('Changed trajectory support')
        data = {f:(r[f] if f in ('scene','track','status') else int(r[f])) for f in run.TRACK}
        x = np.asarray([[int(r[name+'_'+f]) for f in ('hit','stale')] for name in arms])
        if x.min()<0 or np.any(x[:,0]>data['target']+data['entered']) or np.any(x[:,1]>data['vacated']):
            raise ValueError('Invalid track counts')
        for j,name in enumerate(('still','short','joint' if k==1 else 'whole')):
            if not np.array_equal(x[j],[int(original[name+'_'+f]) for f in ('hit','stale')]):
                raise ValueError('Original event changed')
        traces.append(dict(data,values=x))
    if replay or len(traces)!=meta['matched_tracks']:
        raise ValueError('Missing track records')
    events = []
    for r in stats.read(path/'ground.csv.gz'):
        q = {k:(v if k in ('scene','origin','track','kind','method') else int(v)) for k,v in r.items()}
        if old.frame(q) not in tables:
            raise ValueError('Wrong event horizon')
        events.append(q)
    verify_events(events)
    if len(events)!=meta['ground_events']*len(arms):
        raise ValueError('Missing support columns')
    changes = defaultdict(dict)
    for r in stats.read(path/'changes.csv.gz'):
        key = old.frame(r)
        name = r['method']
        if key not in tables or name in changes[key]:
            raise ValueError('Unexpected action')
        v = np.array([float(r[f]) for f in BUDGET])
        count = tables[key][name].trace()-tables[key]['frozen'].trace()
        if ((v<0.).any() or not np.isfinite(v).all() or count!=v[3]-v[4]
            or v[2]<v[3]+v[4] or (key[-1]==2 and v[1]!=0.)):
            raise ValueError('Unverified correction or mass')
        changes[key][name] = v
    if set(tables)!=set(changes):
        raise ValueError('Missing action records')
    for data in changes.values():
        if set(data)!=set(arms) or data['frozen'][2]:
            raise ValueError('Missing frozen action')
        for names in ((*run.surface.SERIES[:9],'span_equal','cover_equal'),('span','span_context'),
                      ('cover','cover_reverse','cover_unsigned')):
            x = np.stack([data[n][:2] for n in names])
            if not np.allclose(x,x[:1],rtol=1.e-5,atol=1.e-5):
                raise ValueError('Different per-frame motion budget')
    return tables,traces,events,changes


TRIPLE = ('entry','floor','clear','floor_clear','triple','entry_delta','release_delta','interaction')


def paired(tracks,events):
    """All pairs of a new-position voxel and a witnessed old column of one car.

    Each old column requires *both* the exact local ground category and a
    free voxel at the old body witness. The two labels are never factored.
    """
    support = defaultdict(dict)
    def frame_car(r):
        return (*old.frame(r),r['track'])
    for r in events:
        if r['origin']!='source' or r['kind']!='departed':
            continue
        key = frame_car(r)
        if r['method'] in support[key]:
            raise ValueError('Ambiguous departure')
        support[key][r['method']] = r
    index = arms.index('frozen')
    rows,scores = defaultdict(list),defaultdict(list)
    for r in tracks:
        key = frame_car(r)
        if r['cls']!=4 or not r['entered'] or key not in support:
            continue
        group = [support[key][arm] for arm in arms]
        n = group[index]['columns']
        if not all(q['columns']==n for q in group) or not r['vacated']:
            raise ValueError('Missing vacancy or surface witness')
        entered = r['values'][:,0]/r['entered']
        top,bottom,joint = (np.asarray([q[f] for q in group])/n for f in ('body','hit','joint'))
        product = entered*joint
        a = (entered-entered[index])*joint[index]
        b = (joint-joint[index])*entered[index]
        cross = (entered-entered[index])*(joint-joint[index])
        if not np.allclose(product-product[index],a+b+cross,rtol=0.,atol=1.e-12):
            raise ValueError('Unmatched entry and release')
        k = r['step']
        # The first support field in stats.balance is called target. Here it
        # records the number of eligible ground columns (CSV name "columns").
        rows[k].append(dict(r,target=n))
        scores[k].append(np.stack((entered,bottom,top,joint,product,a,b,cross),1))
    result = {}
    for k,items in rows.items():
        for (scope,weight),(info,x) in stats.balance(items,scores[k],v174.SCENES).items():
            for arm,values in zip(arms,x):
                result[k*.5,scope,weight,arm] = info,100*values
    return result


def collect(hist,tracks,events,changes):
    total,regions,floors,impact = {},{},{},{}
    for k in (1,2):
        for scope,include in stats.scopes(v174.SCENES):
            active = [key for key in hist if key[0] in include and key[2]==k]
            for arm in arms:
                cm = sum(hist[key][arm] for key in active)
                info = (len(active),int(cm.sum()))
                total[k*.5,scope,arm] = info,labels(cm)
                impact[k*.5,scope,arm] = info,np.sum([changes[q][arm] for q in active],0)
        for c,moving in product((4,7),(True,False)):
            rows = [r for r in tracks if r['step']==k and r['cls']==c and bool(r['entered'])==moving]
            values = np.stack([r['values'] for r in rows])
            hit = values[:,:,0]/np.array([r['entered']+r['target'] for r in rows])[:,None]
            if moving:
                stale = values[:,:,1]/np.array([r['vacated'] for r in rows])[:,None]
                scores = np.stack([hit,stale,hit*(1-stale)],axis=2)
                fields = ('entered','vacated','joint')
            else:
                scores = hit[:,:,None]
                fields = ('static',)
            for (scope,weight),(info,x) in stats.balance(rows,scores,v174.SCENES).items():
                for arm,line in zip(arms,x):
                    for f,v in zip(fields,line):
                        regions[k*.5,c,scope,weight,arm,f] = info,np.asarray([100*v])
    grouped = defaultdict(list)
    for r in events:
        name = r['method']
        grouped[r['step']*.5,r['origin'],r['kind'],name].append(r)
    for key,rows in grouped.items():
        n = np.array([r['columns'] for r in rows])
        x = np.array([[r[f] for f in run.FLOOR] for r in rows])
        meta,v = ground.balance(rows,n,x,{s:s for s in v174.SCENES})
        info = meta[:1]+meta[2:]
        for weight in ('column','scene','track'):
            floors[(*key,weight)] = info,100*v[weight]
        floors[(*key,'raw')] = info,x.sum(0)
    return total,regions,floors,impact,paired(tracks,events)


def run_all(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    source = root.parent/'v202'/'held'
    files = [Path(__file__),Path(ground.__file__),Path(v174.__file__)]
    reports = []
    ref = None
    for seed in (0,1):
        hist,changes,tracks,events = {},{},[],[]
        for fold in run.m.FOLDS:
            path = root/'held'/f'{fold}_{seed}'
            h,t,e,c = load(path,source/path.name,fold,seed)
            hist.update(h)
            changes.update(c)
            tracks.extend(t)
            events.extend(e)
            files.append(path/'run.json')
        ids = [tuple(r[f] for f in run.TRACK) for r in tracks]
        floor = [tuple(r[f] for f in run.GROUND) for r in events if r['method']=='frozen']
        labels = {key:x['frozen'].sum(1).tolist() for key,x in hist.items()}
        if (Counter(h for _,_,h in hist)!=Counter({1:206,2:206}) or len(set(ids))!=len(ids)
            or (seed and ref!=(ids,floor,labels))):
            raise ValueError('Unmatched seeds')
        ref = ids,floor,labels
        reports.append(collect(hist,tracks,events,changes))
    metrics,regions,ground_rows,impact,triple = (list(v174.rows([v[j] for v in reports])) for j in range(5))
    out.mkdir(parents=True)
    h = ('seed','seconds','scope','method','frames','voxels')
    stats.write(out/'metrics.csv.gz',(*h,*GLOBAL),metrics)
    stats.write(out/'overall.csv',(*h,*GLOBAL),(r for r in metrics if r[2]=='all'))
    stats.write(out/'effects.csv.gz',(*h,*BUDGET),impact)
    s = ('seed','seconds','class','scope','weight','method','metric','scenes','tracks',
         'observations','target','entered','vacated','percent')
    stats.write(out/'regions.csv.gz',s,regions)
    stats.write(out/'motion.csv',s,(r for r in regions if r[0]=='avg' and r[3]=='all'))
    stats.write(out/'ground.csv',('seed','seconds','origin','kind','method','weight','scenes','tracks',
                'observations','columns',*run.FLOOR),ground_rows)
    title = ('seed','seconds','scope','weight','method','scenes','tracks','observations','columns',
             'entered','vacated',*TRIPLE)
    stats.write(out/'triple.csv.gz',title,triple)
    stats.write(out/'joint.csv',title,(r for r in triple if r[0]=='avg' and r[2]=='all'))
    summary = dict(inputs={str(p):stats.digest(p) for p in files},
        outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},matched_confusions=206*2*2*3,
        trajectory_observations_per_seed=len(ids),ground_observations_per_seed=len(floor))
    (out/'checks.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('verified',len(ids),'tracks',len(floor),'surface observations per seed')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v210'))
    run_all(cli.parse_args().root)
