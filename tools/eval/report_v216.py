"""Matched CPU scores, visible contact confusions, and same-target observation gaps."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v216 as run
from tools.eval import report_v210 as before
from tools.eval import report_reflect_v174 as pool
from tools.eval import report_v190 as ground
from tools.eval import audit_report_v210 as audit

camera,stats,arms = run.camera,run.stats,run.ARMS
ARCHIVE = 'cuda_v196'
LEGACY = 'reflect_v150'
BASE = Path('experiment_reports/v169')
SCORES = Path('experiment_reports/v190/scores')
CM_FIELDS = (*before.GLOBAL,'truck','car_to_surface','surface_to_car','car_to_empty','empty_to_car')
CLASSES = (4,7)


def metrics(cm):
    if cm.shape!=(18,18) or cm.min()<0 or not cm.sum():
        raise ValueError('Invalid confusion')
    truck = cm[10,10]/max(1,cm[10,:].sum()+cm[:,10].sum()-cm[10,10])
    return np.r_[before.labels(cm),100*truck,cm[4,11:15].sum(),cm[11:15,4].sum(),cm[4,17],cm[17,4]]


def frame(r):
    return r['scene'],int(r['anchor']),int(r['step'])


def verify(path,seed):
    m = json.loads((path/'run.json').read_text())
    if (m['seed']!=seed or m['windows']!=162 or m['anchors']!=138 or m['threads']!=1 or
        any(stats.digest(Path(p))!=h for p,h in m['inputs'].items()) or
        any(stats.digest(path/f)!=h for f,h in m['outputs'].items())):
        raise ValueError('Changed replay, split, input or checkpoint')
    return m


def original(seed):
    path = BASE/f'reflect_{seed}'
    meta = json.loads((path/'run.json').read_text())
    if (meta['seed']!=seed or meta['counts_sha256']!=stats.digest(path/'counts.csv.gz') or
        meta['instances_sha256']!=stats.digest(path/'instances.csv.gz')):
        raise ValueError('Original v150 CPU evidence changed')
    old = stats.read_cm(path/'counts.csv.gz')['natural']
    cuda = stats.read_cm(camera.REFERENCE/'counts.csv.gz',seed)['natural']
    if set(old)!=set(cuda):
        raise ValueError('Different validation sites')
    return {(s,i,k):(old[s,i,t,k],v) for (s,i,t,k),v in cuda.items() if t==i+k}


def matrices(path,seed):
    known = original(seed)
    records = defaultdict(dict)
    parity = {}
    for r in stats.read(path/'parity.csv'):
        key = frame(r)
        if key in parity:
            raise ValueError('Duplicate reference comparison')
        parity[key] = (int(r['visible']),int(r['cuda_count_distance']))
    for r in stats.read(path/'counts.csv.gz'):
        key = frame(r)
        name = r['method']
        cm = np.asarray([int(r[c]) for c in stats.CM]).reshape(18,18)
        if key not in known or name in records[key] or name not in arms or cm.min()<0:
            raise ValueError('Unexpected confusion')
        records[key][name] = cm
    if set(records)!=set(known) or set(parity)!=set(records):
        raise ValueError('Incomplete reference comparisons')
    for (s,i,k),data in records.items():
        old,cuda = known[s,i,k]
        if set(data)!=set(arms) or not old.sum():
            raise ValueError('Missing measured arm')
        base = data['still']
        if parity[s,i,k]!=(int(base.sum()),int(np.abs(base-cuda).sum()//2)):
            raise ValueError('Wrong CPU to CUDA confusion distance')
        if k not in (1,2) and not all(np.array_equal(x,base) for x in data.values()):
            raise ValueError('Changed prediction outside active horizons')
        if k==2 and not np.array_equal(data['geometry'],data['current_world']):
            raise ValueError('Extra historical motion at one second')
        data[LEGACY],data[ARCHIVE] = old,cuda
        if not all(np.array_equal(x.sum(1),base.sum(1)) for x in data.values()):
            raise ValueError('Class support differs')
    if Counter(k for _,_,k in records)!=stats.COVERAGE:
        raise ValueError('Expected 162 and four times 138')
    for (s,i,k),data in records.items():
        observed = records[s,i+k,0]
        if not np.array_equal(data['still'].sum(1),observed['still'].sum(1)):
            raise ValueError('Target support does not match its own current-frame record')
    return records,parity


def check_layer(data):
    if set(data)!=set(arms):
        raise ValueError('Missing height control')
    ref = data['still']
    for name,x in data.items():
        n = int(x[0])
        if (not n or n!=ref[0] or (x<0).any() or (x>n).any() or x[4:7].sum()>n or
            x[2]-x[3]!=x[1]-ref[1] or x[2]+x[3]>x[-1] or x[7:-1].sum()>x[-1]
            or (name=='still' and x[-1])):
            raise ValueError('Invalid height transitions')


def heights(path,hist):
    levels = defaultdict(dict)
    for r in stats.read(path/'layers.csv.gz'):
        key = r['scene'],int(r['step']),r['layer']
        if r['scene'] not in stats.SCENES or key[1] not in range(5) or r['method'] in levels[key]:
            raise ValueError('Invalid stratum')
        levels[key][r['method']] = np.asarray([int(r[f]) for f in run.study.COUNTS])
    for values in levels.values():
        check_layer(values)
    for s,k,name in product(stats.SCENES,range(5),arms):
        data = [v[name] for (scene,h,layer),v in levels.items()
                if scene==s and h==k and layer in audit.PARTS]
        cm = sum(v[name] for (scene,_,h),v in hist.items() if scene==s and h==k)
        if not np.array_equal(sum(data)[[0,1,4,5,6]],[cm.sum(),cm.trace(),cm[:,4].sum(),
                                                      cm[:,11:15].sum(),cm[:,17].sum()]):
            raise ValueError('Height partition failed')
    return levels


def partitions(by,cm):
    """Disjoint vehicle-height and motion sets, without adding overlapping gains."""
    n = len(run.study.COUNTS)
    def get(name):
        return by.get(name,np.zeros(n,dtype=np.int64))
    low = get('car_low_known')+get('car_low_other')
    high = get('car_higher')
    entering = get('entered')
    paired_low = get('entered_low')
    paired_upper = entering-paired_low
    a = dict(entered_low=paired_low,entered_higher=paired_upper,
             remaining_low=low-paired_low,remaining_higher=high-paired_upper)
    b = dict(below=get('ground_below'),other_surface=get('ground_other'),
             vacant=get('vacated'),other_air=get('air')-get('vacated'),other=get('other'))
    if (any((v<0).any() for v in (*a.values(),*b.values())) or
        sum(v[4] for v in b.values())!=cm[:,4].sum()-cm[4,4] or
        sum(v[0] for v in a.values())!=cm[4].sum() or
        sum(v[0] for v in (*a.values(),*b.values()))!=cm.sum() or
        any(v[4]!=v[1] or v[4]+v[5]+v[6]>v[0] for v in a.values())):
        raise ValueError('Overlapping motion, height or background strata')
    return {**a,**b}


def upper_bound(cm,by):
    """Separate hindsight corrections. They overlap and must never be added."""
    tp = int(cm[4,4])
    union = int(cm[4].sum()+cm[:,4].sum()-tp)
    if not union:
        raise ValueError('No car support')
    def field(layer,q):
        return int(by[layer][run.study.COUNTS.index(q)]) if layer in by else 0
    def missing(layer):
        return field(layer,'support')-field(layer,'hit')
    def extra(a,b):
        if (a<0 or b<0 or a>cm[4].sum()-tp or b>cm[:,4].sum()-tp):
            raise ValueError('Impossible number of corrections')
        return 100*((tp+a)/(union-b)-tp/union)
    low = field('car_low_known','surface')+field('car_low_other','surface')
    high = field('car_higher','surface')
    below = field('ground_below','car')
    other = field('ground_other','car')
    if low+high!=cm[4,11:15].sum() or below+other!=cm[11:15,4].sum():
        raise ValueError('Incorrect ground and car confusion allocation')
    corrected = cm.copy()
    for j in range(11,15):
        corrected[4,4] += corrected[4,j]
        corrected[j,j] += corrected[j,4]
        corrected[4,j] = corrected[j,4] = 0
    entered = missing('entered')
    vacated = field('vacated','car')
    return np.array([tp,union,entered,vacated,low,high,below,other,extra(entered,vacated),
                     extra(low,below),extra(low+high,below+other),metrics(corrected)[0]-metrics(cm)[0]])


LIMITS = ('car_tp','car_union','missed_entry','stale_car','low_to_surface','higher_to_surface',
          'below_to_car','other_surface_to_car','paired_car_gain','low_car_gain',
          'all_swap_car_gain','all_swap_miou17_gain')


def ground_events(path,seed,info,hist):
    legacy = SCORES/f'seed_{seed}'
    m = json.loads((legacy/'run.json').read_text())
    if (m['seed']!=seed or stats.digest(legacy/'events.csv.gz')!=m['outputs']['events.csv.gz']):
        raise ValueError('Different ground control')
    old = {}
    for r in stats.read(legacy/'events.csv.gz'):
        if r['origin']=='source' and r['method']=='still' and r['population']=='all':
            key = r['scene'],int(r['start']),int(r['lead']),r['track'],r['kind'],int(r['columns'])
            if key in old or key[1]+key[2]!=int(r['target_frame']):
                raise ValueError('Bad ground identity')
            old[key] = [int(r[q]) for q in ('hit','body','joint')]
    items,departed = [],{}
    for r in stats.read(path/'ground.csv.gz'):
        row = {q:(r[q] if q in ('track','kind','scene') else int(r[q])) for q in run.GROUND}
        key = tuple(row[q] for q in run.GROUND)
        if key not in old or frame(r) not in hist:
            raise ValueError('Unmatched witnessed column')
        x = [[int(r[a+'_'+f]) for f in ('hit','body','joint')] for a in arms]
        x = np.array([*x,old.pop(key)])
        n = row['columns']
        if (n<1 or (x<0).any() or (x>n).any() or np.any(x[:,2]>x[:,:2].min(1)) or
            np.any(x[:,2]<x[:,:2].sum(1)-n) or (row['step']>2 and (x[:-1]!=x[0]).any())):
            raise ValueError('Wrong body or ground support')
        if row['kind']=='departed':
            departed[key[:4]] = n,x
        items.append(dict(row,values=x))
    if old or len(items)!=info['surfaces']:
        raise ValueError('Incomplete ground replay')
    return items,departed


def vehicle(r):
    return (*frame(r),r['track'])


def tracks(path,seed,departed,info,hist):
    source = BASE/f'reflect_{seed}'/'instances.csv.gz'
    old = {vehicle(r):r for r in stats.read(source) if int(r['step'])>0 and
           (int(r['static']) or (int(r['entered']) and int(r['vacated'])))}
    alias = Counter(vehicle(r) for r in json.loads((BASE/'overlap.json').read_text())['rows'])
    rows,excluded = [],[]
    for r in stats.read(path/'tracks.csv.gz'):
        key = vehicle(r)
        orig = old.pop(key)
        q = {f:(r[f] if f in ('scene','kind','track') else int(r[f])) for f in run.EVENT}
        moving = q['kind']=='moving'
        region = 'entered' if moving else 'target'
        if (key[:3] not in hist or q['cls']!=int(orig['cls']) or q['kind']!=orig['status']
            or q[region]!=int(orig[region]) or q['vacated']!=int(orig['vacated'])-alias.get(key,0)
            or q[region]<=0 or bool(q['vacated'])!=moving or q['cls'] not in CLASSES):
            raise ValueError('Unmatched trajectory support')
        y = np.asarray([[int(r[n+'_'+f]) for f in run.MEASURE] for n in arms])
        if (y.min()<0 or np.any(y[:,0]>q[region]) or np.any(y[:,1]>q['vacated'])
            or (q['step']>2 and (y!=y[0]).any())):
            raise ValueError('Invalid instance hit')
        n,g = departed.get(key,(0,np.zeros((len(arms)+1,3),dtype=int)))
        if n!=q['columns'] or not np.array_equal(g[:-1],y[:,2:]):
            raise ValueError('Inconsistent triple evidence')
        # The two ambiguous pedestrian events use all unambiguous voxels in
        # the fresh run. Legacy outputs contain only full, unsplit counts.
        if key in alias:
            excluded.append(key)
            continue
        base = [int(orig[region+'_natural_hit']),int(orig['vacated_natural_occupied']),*g[-1]]
        rows.append(dict(q,values=np.vstack((y,base))))
    if old or len(rows)+len(excluded)!=info['records'] or set(excluded)!=set(alias):
        raise ValueError('Missing event or unmatched historical overlap')
    return rows,excluded


def consistency(path,seed,info):
    data = list(stats.read(path/'timing.csv.gz'))
    if len(data)!=276 or len({frame(r) for r in data})!=276:
        raise ValueError('Invalid action count')
    timing = []
    for k in (1,2):
        subset = [r for r in data if int(r['step'])==k]
        if len(subset)!=138:
            raise ValueError('Invalid active coverage')
        for r in subset:
            amount = np.array([float(r[f]) for f in run.ACTIONS]).reshape(-1,2)
            if (not np.isfinite(amount).all() or (amount<0).any()
                or not np.allclose(amount[[1,2,5]],amount[0],rtol=1.e-5,atol=1.e-5)
                or amount[6,1] or amount[6,0]!=amount[0,0] or (k==2 and amount[:,1].any())):
                raise ValueError('Invalid active budget')
        for name in (*run.CLOCK,*run.ACTIONS):
            x = np.array([float(r[name]) for r in subset])
            timing.append((seed,k*.5,name,len(x),x.mean(),np.median(x),np.percentile(x,90),x.sum()))
    return timing


def total_scores(hist,levels,dist):
    table,layers,limits,gaps,parity,partition = {},{},{},{},{},{}
    names = (*arms,LEGACY,ARCHIVE)
    for scope,keep in stats.scopes(stats.SCENES):
        for k in range(5):
            use = [key for key in hist if key[0] in keep and key[2]==k]
            matched = [(s,i+k,0) for s,i,_ in use]
            support = (len(use),int(sum(dist[key][0] for key in use)))
            denom = support[1]
            l1 = sum(dist[key][1] for key in use)
            parity[k*.5,scope] = support,np.array([l1,100*l1/denom])
            for name in names:
                cm = sum(hist[key][name] for key in use)
                values = metrics(cm)
                table[k*.5,scope,name] = support,values
                if k:
                    control = name if name in (LEGACY,ARCHIVE) else 'still'
                    observed = sum(hist[key][control] for key in matched)
                    now = metrics(observed)
                    gaps[k*.5,scope,name] = support,np.r_[now[:5],now[:5]-values[:5]]
                if name in arms:
                    layer = defaultdict(lambda:np.zeros(len(run.study.COUNTS),np.int64))
                    for (s,h,q),by in levels.items():
                        if h==k and s in keep:
                            layer[q] += by[name]
                    for q,data in layer.items():
                        layers[k*.5,scope,q,name] = (),data
                    limits[k*.5,scope,name] = support,upper_bound(cm,layer)
                    for group,v in partitions(layer,cm).items():
                        partition[k*.5,scope,group,name] = (),v
        for name in names:
            group = [table[h*.5,scope,name] for h in range(1,5)]
            support = tuple(map(sum,zip(*(v[0] for v in group))))
            table['future',scope,name] = support,np.mean([v[1] for v in group],axis=0)
            keys = [q for q in hist if q[2]==0 and q[0] in keep and (*q[:2],1) in hist]
            cm = sum(hist[key][name] for key in keys)
            table['anchor',scope,name] = (len(keys),int(cm.sum())),metrics(cm)
    return table,layers,limits,gaps,parity,partition


def region_scores(rows,events):
    regions,floors = {},{}
    names = (*arms,LEGACY)
    for k,cls in product(range(1,5),CLASSES):
        selected = [r for r in rows if r['step']==k and r['cls']==cls]
        groups = dict(moving=[r for r in selected if r['kind']=='moving'],
                      static=[r for r in selected if r['kind']!='moving'])
        groups['triple'] = [r for r in groups['moving'] if r['columns']]
        for kind in ('parked','stopped','standing'):
            groups[kind] = [r for r in groups['static'] if r['kind']==kind]
        for group,items in groups.items():
            if not items:
                continue
            x = np.stack([r['values'] for r in items])
            def count(f):
                return np.array([r[f] for r in items])[:,None]
            hit = x[:,:,0]/(count('target')+count('entered'))
            fields = ['hit']
            values = [hit]
            if group in ('moving','triple'):
                stale = x[:,:,1]/count('vacated')
                fields.extend(['stale','joint'])
                values.extend([stale,hit*(1-stale)])
            if group=='triple':
                floor,clear,joint = (x[:,:,i]/count('columns') for i in (2,3,4))
                fields.extend(['floor','clear','floor_clear','triple'])
                values.extend([floor,clear,joint,hit*joint])
                items = [dict(r,target=r['columns']) for r in items]
            for (scope,weight),(info,data) in stats.balance(items,np.stack(values,2)).items():
                for name,line in zip(names,data):
                    for field,val in zip(fields,line):
                        regions[k*.5,scope,cls,group,weight,name,field] = info,np.asarray([100*val])
    for k,kind in product(range(1,5),('departed','parked','stopped','retained')):
        items = [r for r in events if r['step']==k and r['kind']==kind]
        if not items:
            continue
        n = np.array([r['columns'] for r in items])
        for i,name in enumerate(names):
            values = np.stack([r['values'][i] for r in items])
            support,data = ground.balance(items,n,values,{s:s for s in stats.SCENES})
            info = support[:1]+support[2:]
            for weight in ('track','scene','column'):
                floors[k*.5,kind,weight,name] = info,100*data[weight]
            floors[k*.5,kind,'raw',name] = info,values.sum(0)
    return regions,floors


def verify_archive(table,seed,checkpoint):
    seen = set()
    for r in stats.read(camera.REFERENCE/'metrics.csv'):
        if int(r['seed'])!=seed or r['scene'] not in ('all','full_3d'):
            continue
        k = float(r['seconds'])
        key = 'anchor' if not k and r['scene']=='all' else k
        count,x = table[key,'all',ARCHIVE]
        fields = ('miou17','geo','dynamic8','car','ped','road','truck')
        actual = [x[CM_FIELDS.index(f)] for f in fields]
        if (not np.allclose(actual,[float(r[f]) for f in fields],rtol=0.,atol=1.e-6)
            or count[0]!=int(r['anchors']) or checkpoint!=r['checkpoint_sha256'] or key in seen):
            raise ValueError('Registered scores disagree with checkpoint or raw counts')
        seen.add(key)
    if len(seen)!=6:
        raise ValueError('Expected all GPU horizons and the matched 3D subset')


def collect(root,seed):
    path = root/f'seed_{seed}'
    meta = verify(path,seed)
    hist,delta = matrices(path,seed)
    levels = heights(path,hist)
    events,departed = ground_events(path,seed,meta,hist)
    boxes,omitted = tracks(path,seed,departed,meta,hist)
    timing = consistency(path,seed,meta)
    totals = total_scores(hist,levels,delta)
    verify_archive(totals[0],seed,meta['checkpoint'])
    support = dict(identities=[tuple(r[f] for f in run.EVENT) for r in boxes],
                    ground=[tuple(r[f] for f in run.GROUND) for r in events],
                    omitted=omitted)
    return (*totals,*region_scores(boxes,events)),timing,support


def run_all(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    files = [Path(__file__),Path(stats.__file__),Path(before.__file__),Path(pool.__file__),
             Path(ground.__file__),Path(audit.__file__),camera.REFERENCE/'counts.csv.gz',
             camera.REFERENCE/'metrics.csv',BASE/'overlap.json']
    reports,timings = [],[]
    support = None
    for seed in (0,1):
        result,elapsed,items = collect(root,seed)
        if seed and support!=items:
            raise ValueError('Changed support between seeds')
        support = items
        reports.append(result)
        timings.extend(elapsed)
        files.extend((root/f'seed_{seed}'/'run.json',BASE/f'reflect_{seed}'/'run.json',
                      SCORES/f'seed_{seed}'/'run.json'))
    total,layers,limits,gaps,parity,partition,regions,floors = (
        list(pool.pooled([x[j] for x in reports])) for j in range(8))
    out.mkdir(parents=True)
    def write(file,fields,rows,reduced=None):
        stats.write(out/(file+'.csv.gz'),fields,rows)
        if reduced is not None:
            stats.write(out/(reduced+'.csv'),fields,(r for r in rows if r[2]=='all'))
    scope = ('seed','seconds','scope')
    title = (*scope,'method','frames','voxels')
    write('metrics',(*title,*CM_FIELDS),total,'overall')
    write('layers',(*scope,'layer','method',*run.study.COUNTS),layers,'transition')
    write('partition',(*scope,'region','method',*run.study.COUNTS),partition,'disjoint')
    write('limits',(*title,*LIMITS),limits,'opportunities')
    names = tuple(f'{q}_{f}' for q in ('observed','gap') for f in CM_FIELDS[:5])
    write('observed',(*title,*names),gaps,'gaps')
    stats.write(out/'agreement.csv',(*scope,'frames','visible','cuda_count_distance','distance_percent'),parity)
    write('regions',(*scope,'class','kind','weight','method','metric','scenes','tracks','observations',
                     'target_or_columns','entered','vacated','percent'),regions,'motion')
    stats.write(out/'ground.csv',('seed','seconds','kind','weight','method','scenes','tracks','observations',
                                  'columns','hit','body','joint'),floors)
    stats.write(out/'timing.csv',('seed','seconds','quantity','frames','average','median','p90','total'),timings)
    summary = dict(inputs={str(f):stats.digest(f) for f in files},
                   outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                   checked_gpu_counts=1428,checked_gpu_metric_groups=12,
                   common_motion_observations_per_seed=len(support['identities']),
                   ground_observations_per_seed=len(support['ground']),
                   ambiguous_omitted_from_matched_tables=support['omitted'])
    (out/'checks.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('checked',summary['common_motion_observations_per_seed'],'tracks',
          summary['ground_observations_per_seed'],'surface observations per seed')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v216'))
    run_all(cli.parse_args().root)
