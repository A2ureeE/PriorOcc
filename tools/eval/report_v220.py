"""Audit v211 controls and quantify causal motion, history, and observed-pose gaps."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v220 as run
from tools.eval import report_v216 as old

stats,arms,camera = run.stats,run.ARMS,run.camera
read = stats.read
frame,metrics,CM_FIELDS,LIMITS = old.frame,old.metrics,old.CM_FIELDS,old.LIMITS
ground,pool = old.ground,old.pool
CLASSES = old.CLASSES
CTRL = ('static','still','no_history')
COUNTS = run.study.COUNTS
ARCHIVE = Path('experiment_reports/v216')
FILES = ('tracks','ground')


def verify(path):
    meta = json.loads((path/'run.json').read_text())
    if (meta['threads']!=1 or meta['anchors']!=138 or meta['windows']!=162 or
        tuple(meta['methods'])!=arms or meta['controls']!=3570 or
        any(stats.digest(Path(p))!=h for p,h in meta['inputs'].items()) or
        any(stats.digest(path/f)!=h for f,h in meta['outputs'].items())):
        raise ValueError('Changed stream, input or output')
    return meta


def controls(path):
    parity = {}
    for r in read(path/'parity.csv.gz'):
        key = (*frame(r),r['method'])
        if key in parity:
            raise ValueError('Duplicate parity row')
        parity[key] = int(r['visible']),int(r['cuda_count_distance'])
    if len(parity)!=3570:
        raise ValueError('Missing archive check')
    return parity


def load_counts(path):
    with np.load(path/'counts.npz',allow_pickle=False) as z, np.load(camera.REFERENCE/'counts.npz',allow_pickle=False) as a:
        if (tuple(z['methods'])!=arms or tuple(a['modes'])!=camera.ref.MODES or
            any(not np.array_equal(z[k],a[k]) for k in ('scenes','tokens','indices','anchor'))):
            raise ValueError('Unmatched frame or scene')
        counts = z['cm'].astype(np.int64)
        keep = np.broadcast_to(z['anchor'][:,None],(162,5)).copy()
        keep[:,0] = True
        if (counts.shape!=(2,len(arms),162,5,18,18) or counts.min()<0 or
            not np.all((counts.sum((-1,-2))>0)==keep) or
            not np.array_equal(counts[0,arms.index('static')],counts[1,arms.index('static')])):
            raise ValueError('Invalid archive dimensions or support')
        keys = [(str(z['scenes'][j]),int(z['indices'][j]),k) for j,k in zip(*np.nonzero(keep))]
        if len(set(keys))!=714 or Counter(q[2] for q in keys)!=stats.COVERAGE:
            raise ValueError('Wrong target counts')
        return counts[:,:,keep],keys,dict(zip(camera.ref.MODES,a['cm'][:,keep].astype(np.int64)))


def matrices(data,seed,parity):
    counts,keys,archive = data
    mapping = dict(zip(CTRL,('static','fitted'+str(seed),'no_image_history'+str(seed))))
    hist,dist = {},{}
    for j,key in enumerate(keys):
        s,i,k = key
        h = dict(zip(arms,counts[seed,:,j]))
        for name in CTRL:
            origin = mapping[name]
            cuda = archive[origin][j]
            h['cuda_'+name] = cuda
            d = int(np.abs(cuda-h[name]).sum()//2)
            if parity[(*key,origin)]!=(int(cuda.sum()),d):
                raise ValueError('Replay distance mismatch')
            dist[key,name] = int(cuda.sum()),d
        if not all(np.array_equal(v.sum(1),h['still'].sum(1)) for v in h.values()):
            raise ValueError('Truth support differs')
        if k not in (1,2):
            pairs = [(a,'still') for a in run.prior.ARMS[1:]]
            pairs.extend([('geometry','still'),('pose_geometry','pose_still'),
                          ('motion_only','no_history'),('pose_motion_only','pose_no_history')])
            if any(not np.array_equal(h[a],h[b]) for a,b in pairs):
                raise ValueError('Motion changed an inactive time')
        if not k and any(not np.array_equal(h[name],h[name[5:]]) for name in run.RETRO):
            raise ValueError('Pose affected present')
        if k==2 and not np.array_equal(h['current_world'],h['geometry']):
            raise ValueError('Movement of old observations after one second')
        hist[key] = h
    for (s,i,k),item in hist.items():
        if not np.array_equal(item['still'].sum(1),hist[s,i+k,0]['still'].sum(1)):
            raise ValueError('Observation gap uses a different target')
    return hist,dist,mapping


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


def heights(path,hist,seed):
    levels = defaultdict(dict)
    for r in stats.read(path/'layers.csv.gz'):
        if int(r['seed'])!=seed:
            continue
        key = r['scene'],int(r['step']),r['layer']
        if r['scene'] not in stats.SCENES or key[1] not in range(5) or r['method'] in levels[key]:
            raise ValueError('Invalid stratum')
        levels[key][r['method']] = np.asarray([int(r[f]) for f in run.study.COUNTS])
    for values in levels.values():
        check_layer(values)
    for s,k,name in product(stats.SCENES,range(5),arms):
        data = [v[name] for (scene,h,layer),v in levels.items()
                if scene==s and h==k and layer in old.audit.PARTS]
        cm = sum(v[name] for (scene,_,h),v in hist.items() if scene==s and h==k)
        if not np.array_equal(sum(data)[[0,1,4,5,6]],[cm.sum(),cm.trace(),cm[:,4].sum(),
                                                      cm[:,11:15].sum(),cm[:,17].sum()]):
            raise ValueError('Height partition failed')
    return levels



def comparable(path,seed,file,keys,fields,hist):
    """Verify actual identities and supports against the previous frozen study."""
    other = ARCHIVE/f'seed_{seed}'
    target = file+'.csv.gz'
    if stats.digest(other/target)!=json.loads((other/'run.json').read_text())['outputs'][target]:
        raise ValueError('Changed support reference')
    def key(r):
        return tuple(r[k] for k in keys)
    known = Counter(key(r) for r in read(other/target))
    if not known or max(known.values())!=1:
        raise ValueError('Duplicated reference')
    items = []
    for r in read(path/f'{file}_{seed}.csv.gz'):
        if key(r) not in known or frame(r) not in hist:
            raise ValueError('Unmatched event')
        del known[key(r)]
        q = {k:(r[k] if k in ('track','kind','scene') else int(r[k])) for k in keys}
        y = np.asarray([[int(r[a+'_'+f]) for f in fields] for a in arms])
        n = q['columns']
        t = y[:,-3:]
        if (n<0 or y.min()<0 or t.max()>n or (t[:,2]>t[:,:2].min(1)).any() or
            (t[:,2]<t[:,:2].sum(1)-n).any() or (q['step']>2 and (y[1:8]!=y[0]).any())):
            raise ValueError('Inconsistent joint evidence')
        if file=='tracks':
            if ((y[:,0]>q['target']+q['entered']).any() or (y[:,1]>q['vacated']).any() or
                (q['kind']=='moving')!=bool(q['vacated']) or q['cls'] not in CLASSES):
                raise ValueError('Invalid trajectory support')
        items.append(dict(q,values=y))
    if known:
        raise ValueError('Lost observations')
    return items


def samples(path,seed,hist,meta):
    rows = comparable(path,seed,'tracks',run.prior.EVENT,run.prior.MEASURE,hist)
    events = comparable(path,seed,'ground',run.prior.GROUND,('hit','body','joint'),hist)
    def key(r):
        return tuple(r[f] for f in run.prior.EVENT[:4])
    dep = {key(r):r for r in events if r['kind']=='departed'}
    for r in rows:
        if r['columns']:
            witness = dep.pop(key(r))
            if (witness['columns']!=r['columns'] or not np.array_equal(witness['values'],r['values'][:,2:])):
                raise ValueError('Changed body and ground witnesses')
    # Some witnessed columns have no paired entry or visible empty sample.
    if len(rows)!=meta['labels'] or len(events)!=meta['surfaces']:
        raise ValueError('Different stream scope')
    return rows,events


def region_scores(rows,events):
    regions,floors = {},{}
    names = arms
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



def geometric_reach(path,seed,layers):
    records = {}
    for r in read(path/'reach.csv.gz'):
        if int(r['seed'])!=seed:
            continue
        s,k,a,group = r['scene'],int(r['step']),r['method'],r['layer']
        before = 'pose_still' if a=='pose_geometry' else 'still'
        x = np.array([int(r[q]) for q in run.DIST])
        b = layers[s,k,group]
        if (k not in (1,2) or a not in ('geometry','pose_geometry') or (s,k,a,group) in records
            or min(x)<0 or x[0]!=b[a][0] or x[1]!=b[before][1] or x[2]!=b[a][1] or
            x[2]-x[1]!=x[11]-x[12] or sum(x[3:7])!=x[0] or sum(x[7:11])!=x[0]-x[2] or
            sum(x[13:])!=b[a][4] or np.any(x[7:11]>x[[6,3,4,5]]) or
            np.any(x[13:]>x[[6,3,4,5]])):
            raise ValueError('Credit and debit reach counters are inconsistent')
        records[s,k,a,group] = x
    expected = {(s,k,a,group) for s,k,group in layers if k in (1,2) and group in run.PROBE
                for a in ('geometry','pose_geometry')}
    if set(records)!=expected:
        raise ValueError('Lost an opportunity category')
    scores = {}
    for scope,keep in stats.scopes(stats.SCENES):
        for k,a,group in product((1,2),('geometry','pose_geometry'),run.PROBE):
            hits = [records[s,k,a,group] for s in sorted(keep) if (s,k,a,group) in records]
            if hits:
                scores[k*.5,scope,a,group] = (),sum(hits)
    return scores


def check_registered(table,mapping):
    seen = set()
    checks = ('miou17','geo','dynamic8','car','ped','truck','road')
    reverse = {v:k for k,v in mapping.items()}
    for r in read(camera.REFERENCE/'metrics.csv'):
        if r['scene']!='all' or r['mode'] not in reverse:
            continue
        name = 'cuda_'+reverse[r['mode']]
        k = float(r['seconds'])
        key = ('anchor' if not k and r['subset']=='anchor' else k,'all',name)
        support,x = table[key]
        if (key in seen or support[0]!=int(r['frames']) or
            not np.allclose([x[CM_FIELDS.index(q)] for q in checks],[float(r[q]) for q in checks],
                            atol=1.e-6,rtol=0.)):
            raise ValueError('Archive metrics disagree with counts')
        seen.add(key)
    if len(seen)!=18:
        raise ValueError('Expected three controls, six score groups each')


def total_scores(hist,levels,dist):
    table,layers,limits,gaps,parity,partition = {},{},{},{},{},{}
    names = (*arms,*('cuda_'+a for a in CTRL))
    for scope,keep in stats.scopes(stats.SCENES):
        for k in range(5):
            use = [key for key in hist if key[0] in keep and key[2]==k]
            matched = [(s,i+k,0) for s,i,_ in use]
            support = (len(use),int(sum(dist[key,'still'][0] for key in use)))
            for label in CTRL:
                d = sum(dist[key,label][1] for key in use)
                parity[k*.5,scope,label] = support,np.array([d,100*d/support[1]])
            for name in names:
                cm = sum(hist[key][name] for key in use)
                values = metrics(cm)
                table[k*.5,scope,name] = support,values
                if k:
                    observer = 'still'
                    if name.startswith('cuda_'):
                        observer = name
                    elif name in ('static','no_history','motion_only','pose_no_history','pose_motion_only'):
                        observer = 'static' if name=='static' else 'no_history'
                    now = metrics(sum(hist[key][observer] for key in matched))
                    gaps[k*.5,scope,name] = support,np.r_[now[:5],now[:5]-values[:5]]
                if name in arms:
                    layer = defaultdict(lambda:np.zeros(len(COUNTS),np.int64))
                    for (s,h,q),by in levels.items():
                        if h==k and s in keep:
                            layer[q] += by[name]
                    for q,data in layer.items():
                        layers[k*.5,scope,q,name] = (),data
                    limits[k*.5,scope,name] = support,old.upper_bound(cm,layer)
                    for group,v in old.partitions(layer,cm).items():
                        partition[k*.5,scope,group,name] = (),v
        for name in names:
            group = [table[h*.5,scope,name] for h in range(1,5)]
            support = tuple(map(sum,zip(*(v[0] for v in group))))
            table['future',scope,name] = support,np.mean([v[1] for v in group],axis=0)
            keys = [q for q in hist if q[2]==0 and q[0] in keep and (*q[:2],1) in hist]
            cm = sum(hist[key][name] for key in keys)
            table['anchor',scope,name] = (len(keys),int(cm.sum())),metrics(cm)
    return table,layers,limits,gaps,parity,partition


# Deltas of each conditional effect. These are not additive upper bounds.
PAIRS = dict(image=('still','no_history'),image_after_motion=('geometry','motion_only'),
             movement=('geometry','still'),motion_from_history=('motion_only','no_history'),
             old_route=('geometry','current_world'),contact=('geometry','skip_low'),
             background=('geometry','empty_source'),direction=('geometry','reverse'),
             signed=('geometry','unsigned'),pose=('pose_still','still'),
             pose_given_motion=('pose_geometry','geometry'),movement_given_pose=('pose_geometry','pose_still'),
             image_given_pose=('pose_still','pose_no_history'),
             motion_from_history_given_pose=('pose_motion_only','pose_no_history'))


def differences(table):
    values = {}
    for t,s,method in table:
        if method!='still':
            continue
        for name,(a,b) in PAIRS.items():
            n,va = table[t,s,a]
            m,vb = table[t,s,b]
            if n!=m:
                raise ValueError('Difference without pair')
            values[t,s,name] = n,va-vb
    return values


def motion_error(path):
    rows = list(read(path/'odometry.csv.gz'))
    if len(rows)!=552 or len({frame(r) for r in rows})!=552:
        raise ValueError('Expected 138 windows per horizon')
    for scope,keep in stats.scopes(stats.SCENES):
        for k in range(1,5):
            subset = [r for r in rows if int(r['step'])==k and r['scene'] in keep]
            for q in ('translation_m','yaw_deg','changed_columns'):
                x = np.abs([float(r[q]) for r in subset])
                if q=='changed_columns':
                    x /= 400.
                if not np.isfinite(x).all():
                    raise ValueError('Non-finite displacement')
                yield k*.5,scope,q if q!='changed_columns' else 'changed_pct',len(x),x.mean(),np.median(x),np.percentile(x,90),x.max()


def run_all(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    path = root/'stream'
    meta = verify(path)
    files = [Path(__file__),Path(stats.__file__),Path(old.__file__),Path(old.before.__file__),
             Path(pool.__file__),Path(ground.__file__),Path(old.audit.__file__),path/'run.json',
             camera.REFERENCE/'counts.npz',camera.REFERENCE/'metrics.csv']
    data = load_counts(path)
    measured = controls(path)
    reports = []
    reference = None
    for seed in (0,1):
        hist,dist,mapping = matrices(data,seed,measured)
        levels = heights(path,hist,seed)
        reach = geometric_reach(path,seed,levels)
        boxes,events = samples(path,seed,hist,meta)
        identity = [[tuple(r[f] for f in q) for r in z] for z,q in
                    ((boxes,run.prior.EVENT),(events,run.prior.GROUND))]
        if seed and identity!=reference:
            raise ValueError('Changed support between seeds')
        reference = identity
        summary = total_scores(hist,levels,dist)
        check_registered(summary[0],mapping)
        reports.append((*summary,*region_scores(boxes,events),reach,differences(summary[0])))
        files.append(ARCHIVE/f'seed_{seed}'/'run.json')
    total,layers,limits,gaps,parity,partition,regions,floors,reach,pairs = (
        list(pool.pooled([x[j] for x in reports])) for j in range(10))
    timings = old.consistency(path,'shared',meta)
    drift = list(motion_error(path))
    out.mkdir(parents=True)
    def write(file,fields,rows,reduced=None):
        stats.write(out/(file+'.csv.gz'),fields,rows)
        if reduced is not None:
            stats.write(out/(reduced+'.csv'),fields,(r for r in rows if r[2]=='all'))
    scope = ('seed','seconds','scope')
    title = (*scope,'method','frames','voxels')
    write('metrics',(*title,*CM_FIELDS),total,'overall')
    write('contrasts',(*scope,'contrast','frames','voxels',*CM_FIELDS),pairs,'effects')
    write('reach',(*scope,'method','layer',*run.DIST),reach,'assignment')
    write('layers',(*scope,'layer','method',*COUNTS),layers,'transition')
    write('partition',(*scope,'region','method',*COUNTS),partition,'disjoint')
    write('limits',(*title,*LIMITS),limits,'opportunities')
    names = tuple(f'{q}_{f}' for q in ('observed','gap') for f in CM_FIELDS[:5])
    write('observed',(*title,*names),gaps,'gaps')
    stats.write(out/'agreement.csv',(*scope,'method','frames','visible','cuda_count_distance','distance_percent'),parity)
    write('regions',(*scope,'class','kind','weight','method','metric','scenes','tracks','observations',
                     'target_or_columns','entered','vacated','percent'),regions,'motion')
    stats.write(out/'ground.csv',('seed','seconds','kind','weight','method','scenes','tracks','observations',
                                  'columns','hit','body','joint'),floors)
    stats.write(out/'timing.csv',('seed','seconds','quantity','frames','average','median','p90','total'),timings)
    stats.write(out/'displacement.csv',('seconds','scope','quantity','frames','average','median','p90','maximum'),drift)
    summary = dict(inputs={str(f):stats.digest(f) for f in files},
                   outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                   checked_gpu_counts=3570,checked_unique_gpu_metric_groups=30,
                   motion_observations_per_seed=len(reference[0]),ground_observations_per_seed=len(reference[1]),
                   causal=run.CAUSAL,retrospective=run.RETRO,contrasts=PAIRS)
    (out/'checks.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('checked',summary['motion_observations_per_seed'],'tracks',
          summary['ground_observations_per_seed'],'surface observations per seed')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v220'))
    run_all(cli.parse_args().root)
