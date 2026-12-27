"""Independent support, recognition, height and continuity checks for v190."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import score_v190 as score

stats,ground = score.stats,score.ground
SURFACE_ONLY = set(('body','body_car','body_surface','joint','ordinary','matched_hit','ordinary_hit',
                   'only_body_missed','only_floor_missed','both_missed','floor_ring_recover','raw_car_joint'))
SUMMARY = ('scenes','logs','tracks','observations','columns')
TAGS = ('origin','lead','kind','population','method','scope','weight')


def balance(rows,denom,values,logs):
    """Ratio per event -> track -> scene -> driving log. Columns are separate."""
    if not len(rows) or len(rows)!=len(denom) or len(rows)!=len(values):
        raise ValueError('Empty event aggregation')
    if np.any(denom<=0) or not np.isfinite(values).all():
        raise ValueError('Ineligible observation')
    tracks,scenes,drives = defaultdict(list),defaultdict(list),defaultdict(list)
    for r,n,x in zip(rows,denom,values):
        tracks[r['scene'],r['track']].append(x/n)
    for (scene,_),items in tracks.items():
        scenes[scene].append(np.mean(items,axis=0))
    by = {}
    for scene,items in scenes.items():
        by[scene] = np.mean(items,axis=0)
        drives[logs[scene]].append(by[scene])
    info = (len(scenes),len(drives),len(tracks),len(rows),int(denom.sum()))
    return info,dict(column=values.sum(0)/denom.sum(),
                     track=np.mean([v for s in scenes.values() for v in s],axis=0),
                     scene=np.mean(list(by.values()),axis=0),
                     log=np.mean([np.mean(v,axis=0) for v in drives.values()],axis=0))


def check_logs(folder):
    manifest = json.loads((folder/'run.json').read_text())
    sample = [Path(p) for p in manifest['inputs'] if p.endswith('/sample.json')]
    if len(sample)!=1:
        raise ValueError('Missing source samples')
    path = sample[0].with_name('scene.json')
    meta = json.loads(path.read_text())
    return {r['name']:r['log_token'] for r in meta},path


def vacancy_check(root,phase):
    """Verify the raw v169 marginal before selecting vehicle columns."""
    reference = root.parent/'v169'
    source = (reference/'reach'/'support.csv.gz' if phase=='train'
              else reference/'reflect_0'/'instances.csv.gz')
    old = Counter()
    for r in stats.read(source):
        if r['cls']=='4' and r['status']=='moving':
            old[r['scene'],r['anchor'],r['step']] += int(r.get('all_vacated',r['vacated']))
    frames = {}
    for r in stats.read(root/phase/'anchors.csv'):
        key = r['scene'],r['start'],r['step']
        if key in frames or int(r['v169_vacated'])!=old[key]:
            raise ValueError('Changed raw vacancy marginal')
        frames[key] = old[key]
    if len(frames)!=(824 if phase=='train' else 552) or sum(frames.values())!=sum(old.values()):
        raise ValueError('Incomplete raw vacancy audit')
    return source,len(frames),sum(frames.values())


def phase_support(root,workspace,phase):
    groups,x = score.sites(root,workspace/'v190_sites',phase)
    logs,source = check_logs(root/phase)
    raw,heights = [],[]
    for k,name in ((1,'same_target'),*((j,'source') for j in range(1,5))):
        for kind in ground.KINDS:
            selected = [g for g in groups if g['kind']==kind and g['step']==k and
                        (name=='source' or g['common_target'])]
            if not selected:
                continue
            confirmed = [g for g in selected if g['supported_ground']]
            scenes = sorted({r['scene'] for r in confirmed})
            slots = [(r['target_frame'],int(v)) for r in selected
                    for v in np.unique(x['ordinary'][score.selection(r)]) if v>=0]
            counts = [sum(g[f] for g in selected) for f in ground.COUNT]
            q = np.concatenate([np.arange(g['offset'],g['offset']+g['n']) for g in selected])
            active = q[(x['visible'][q]==1)&(x['support'][q]==1)]
            if len(active)!=counts[ground.COUNT.index('supported_ground')]:
                raise ValueError('Unverified ground subset')
            tally = Counter(zip(x['label'][active],x['ground'][active]%16,
                       (x['witness'][active]-x['ground'][active]) if kind=='departed'
                        else x['projected'][active]-x['ground'][active]))
            header = (phase,name,k*.5,kind)
            heights.extend((*header,*key,n) for key,n in sorted(tally.items()))
            raw.append((*header,len(selected),len({(r['scene'],r['track']) for r in selected}),
                      sum(g['n'] for g in selected),len(scenes),len({logs[s] for s in scenes}),
                      len({(r['scene'],r['track']) for r in confirmed}),len(confirmed),len(set(slots)),*counts))
    return raw,heights,logs,source


def load(folder,seed):
    src = folder/f'seed_{seed}'
    record = json.loads((src/'run.json').read_text())
    if (record['seed']!=seed or record['threads']!=1 or record['windows']!=714
        or any(stats.digest(Path(p))!=h for p,h in record['inputs'].items())
        or any(stats.digest(src/p)!=h for p,h in record['outputs'].items())):
        raise ValueError('Changed per-event measurements')
    rows = []
    seen = set()
    for r in stats.read(src/'events.csv.gz'):
        a = {k:(v if k in ('scene','track','kind','origin','population','method') else int(v))
             for k,v in r.items()}
        identity = tuple(a[k] for k in score.PREFIX)
        if (identity in seen or a['columns']<=0 or any(not 0<=a[k]<=a['columns'] for k in score.MEASURES)
            or a['hit']+a['empty']+a['car']+a['wrong_surface']+a['other']!=a['columns']
            or a['hit']+a['wrong_surface']!=a['any_surface']
            or a['joint']>min(a['body'],a['hit']) or a['ordinary_hit']>a['ordinary']
            or a['matched_hit']>a['ordinary'] or a['higher_hit']>a['higher_air']
            or (a['population']!='all_visible' and
                a['only_body_missed']+a['only_floor_missed']+a['both_missed']+a['joint']!=a['columns'])):
            raise ValueError('Invalid event counts')
        rows.append(a)
        seen.add(identity)
    if len(rows)!=record['rows']:
        raise ValueError('Incomplete event rows')
    return rows


def scopes(items,full):
    yield 'all',items
    if not full:
        return
    for name in stats.SCENES:
        for scope,part in ((name,[r for r in items if r['scene']==name]),
                           ('without:'+name,[r for r in items if r['scene']!=name])):
            if part:
                yield scope,part


def aggregate(rows,logs):
    by = defaultdict(list)
    for r in rows:
        key = (r['origin'],r['lead']*.5,r['kind'],r['population'],r['method'])
        by[key].append(r)
    groups,matched,air = {},{},{}
    for prefix,items in sorted(by.items()):
        role,lag,kind,pop,method = prefix
        full = kind=='departed' and pop=='all' and role!='before'
        for scope,part in scopes(items,full):
            n = np.array([q['columns'] for q in part])
            values = np.array([[q[f] for f in score.MEASURES] for q in part])
            info,x = balance(part,n,values,logs)
            for weight,y in x.items():
                z = list(y)
                for j,field in enumerate(score.MEASURES):
                    if pop=='all_visible' and field in SURFACE_ONLY or (role=='before' and
                            field in ('ordinary','ordinary_hit','matched_hit')):
                        z[j] = np.nan
                groups[prefix+(scope,weight)] = info,np.array(z)
            if pop!='all' or scope!='all' or role=='before':
                continue
            for field,names,out in (('ordinary',('matched_hit','ordinary_hit'),matched),
                                    ('higher_air',('higher_hit',),air)):
                filtered = [q for q in part if q[field]>0]
                if not filtered:
                    continue
                counts = np.array([q[field] for q in filtered])
                actual = np.array([[q[f] for f in names] for q in filtered])
                if field=='ordinary':
                    actual = np.column_stack([actual,actual[:,0]-actual[:,1]])
                info,x = balance(filtered,counts,actual,logs)
                for weight,y in x.items():
                    out[prefix+(scope,weight)] = info,y
    return groups,matched,air


def combined(a,b):
    if set(a)!=set(b):
        raise ValueError('Different seeds')
    for key in sorted(a):
        info,x = a[key]
        second,y = b[key]
        if info!=second or not np.array_equal(np.isnan(x),np.isnan(y)):
            raise ValueError('Different support')
        for seed,z in ((0,x),(1,y),('avg',.5*(x+y))):
            yield (seed,*key,*info,*['' if np.isnan(v) else round(100*v,9) for v in z])


def verify_common(g):
    required = {}
    for key,(n,v) in g.items():
        role,lead,kind,pop,method,scope,weight = key
        if role=='same_target':
            identity = (kind,pop,method,scope,weight)
            if identity not in required:
                required[identity] = n,[]
            if required[identity][0]!=n:
                raise ValueError('The matched target population changed with the lead')
            required[identity][1].append(lead)
        if method=='short' and (lead>1. or lead==0. or role=='before'):
            other = key[:4]+('still',)+key[5:]
            if g[other][0]!=n or not np.allclose(g[other][1],v,equal_nan=True,atol=0.,rtol=0.):
                raise ValueError('Unexpected change on an inactive horizon')
    if any(sorted(q[1])!=[0.,.5,1.,1.5,2.] for q in required.values()):
        raise ValueError('Incomplete current and future comparison')
    return len(required)


def run(root,workspace):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    fields,levels = [],[]
    inputs = {str(Path(__file__)):stats.digest(Path(__file__))}
    raw_verified = {}
    for name in ('train','dev'):
        reference,n,total = vacancy_check(root,name)
        raw_verified[name] = dict(windows=n,voxels=total)
        rows,h,groups,source = phase_support(root,workspace,name)
        fields.extend(rows)
        levels.extend(h)
        for p in (root/name/'run.json',source,reference):
            inputs[str(p)] = stats.digest(p)
    scores = []
    units = 0
    support = None
    for seed in (0,1):
        p = root/'scores'/f'seed_{seed}'/'run.json'
        inputs[str(p)] = stats.digest(p)
        data = load(root/'scores',seed)
        ids = [tuple(r[k] for k in score.PREFIX) for r in data]
        if seed and ids!=support:
            raise ValueError('Different observed events across seeds')
        support = ids
        tables = aggregate(data,groups)
        units += verify_common(tables[0])
        scores.append(tables)
    out.mkdir(parents=True)
    title = ('phase','origin','event_gap','kind')
    stats.write(out/'support.csv',(*title,'all_observations','all_tracks','all_columns',
              'valid_scenes','valid_logs','valid_tracks','valid_observations','unique_ordinary',*ground.COUNT),fields)
    stats.write(out/'heights.csv',(*title,'surface','z','vertical_gap','columns'),levels)
    common = ('seed',*TAGS,*SUMMARY)
    all_scores = list(combined(scores[0][0],scores[1][0]))
    stats.write(out/'metrics.csv.gz',(*common,*score.MEASURES),all_scores)
    stats.write(out/'overall.csv',(*common,*score.MEASURES),
                (r for r in all_scores if r[0]=='avg' and r[4]=='all' and r[6]=='all'))
    for j,(name,values) in enumerate((('ordinary',('ground_hit','ordinary_hit','difference')),
                                   ('above',('ground_false_above',))),1):
        stats.write(out/(name+'.csv'),(*common,*values),combined(scores[0][j],scores[1][j]))
    checks = dict(inputs=inputs,common_schedules_verified=units,matched_event_rows=len(support),
       matched_v169_raw_vacancies=raw_verified,
       log_groups={s:sorted(t for t in stats.SCENES if groups[s]==groups[t]) for s in stats.SCENES},
       outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())})
    (out/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
    print('verified',units,'matched lead schedules and',len(support),'event rows')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--workspace',type=Path,default=Path('work_dirs'))
    options = cli.parse_args()
    run(options.root,options.workspace)
