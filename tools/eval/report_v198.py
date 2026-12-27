"""Independent checks, paired scores and privileged ceilings of v198."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import assess_v198 as audit
from tools.eval import report_v190 as earlier

stats,record = audit.stats,audit.record
METHODS = (*audit.ARMS,*audit.BOUNDS)
GLOBAL = (*stats.GLOBAL,'road','other_flat','sidewalk','terrain','correct','false_air',
          'ground_tp','ground_fp','car_tp','car_fp')
CHANGED = ('miou17','geo','dynamic8','car','ped','road','other_flat','sidewalk','terrain')
TAGS = ('seed','scope','lead','method','windows','voxels')


def metrics(cm):
    hit = np.diag(cm)
    union = cm.sum(1)+cm.sum(0)-hit
    floor = slice(11,15)
    extra = 100*hit[floor]/np.maximum(1,union[floor])
    return np.r_[100*stats.global_metrics(cm),extra,hit.sum(),cm[:17,17].sum(),hit[floor].sum(),
        cm[:,floor].sum()-hit[floor].sum(),cm[4,4],cm[:,4].sum()-cm[4,4]]


def frame(row):
    return row['scene'],int(row['anchor']),int(row['step'])


def check_cm(source,path,seed,checkpoint):
    ref,_,_ = record.old.source_counts(source,seed,checkpoint)
    controls = {(s,i,k):v for (s,i,t,k,a),v in ref.items() if a=='still' and i+k==t}
    tables = defaultdict(dict)
    for r in stats.read(path/'confusion.csv.gz'):
        s,i,k = key = frame(r)
        a = r['method']
        cm = np.array([int(r[f]) for f in stats.CM],np.int64).reshape(18,18)
        if (a in tables[key] or k not in (1,2) or a not in METHODS or
            (cm<0).any() or not np.array_equal(cm.sum(1),controls[key].sum(1))):
            raise ValueError('Mismatch in scored support')
        if a in ('still','short') and not np.array_equal(cm,ref[s,i,i+k,k,('still' if a=='still' else 'forward')]):
            raise ValueError('Original controls changed')
        tables[key][a] = cm
    if len(tables)!=276 or len(controls)!=714:
        raise ValueError('Wrong forecast window count')
    for key,v in controls.items():
        if key[-1] in (1,2):
            if set(tables[key])!=set(METHODS):
                raise ValueError('Missing method')
            previous = tables[key]['short']
            for a in audit.BOUNDS:
                next_cm = tables[key][a]
                if np.any(np.diag(previous)>np.diag(next_cm)):
                    raise ValueError('Invalid privileged ceiling')
                previous = next_cm
        else:
            tables[key] = dict.fromkeys(METHODS,v)
    return tables


def global_tables(tables):
    result = {}
    for scope,scenes in stats.scopes(stats.SCENES):
        for k in range(5):
            frames = [v for (s,_,h),v in tables.items() if k==h and s in scenes]
            for arm in METHODS:
                cm = sum(r[arm] for r in frames)
                result[scope,k*.5,arm] = (len(frames),int(cm.sum())),metrics(cm)
        for arm in METHODS:
            info,x = zip(*(result[scope,k*.5,arm] for k in range(1,5)))
            result[scope,'future',arm] = tuple(map(sum,zip(*info))),np.mean(x,axis=0)
    return result


def global_rows(results):
    for key,(info,x) in results[0].items():
        if results[1][key][0]!=info:
            raise ValueError('Unmatched global metrics')
        scope,h,arm = key
        baseline = [(q[scope,h,'still'][1],q[scope,h,'short'][1]) for q in results]
        for seed,value in ((0,x),(1,results[1][key][1]),('avg',.5*(x+results[1][key][1]))):
            a,b = np.mean(baseline,axis=0) if seed=='avg' else baseline[seed]
            delta = [value[GLOBAL.index(f)]-v[GLOBAL.index(f)] for v in (a,b) for f in CHANGED]
            yield (seed,*key,*info,*np.round(value,10),*np.round(delta,10))


def action_rows(path):
    groups = defaultdict(list)
    seen = set()
    for r in stats.read(path/'actions.csv'):
        scene,i,k = key = frame(r)
        if key in seen:
            raise ValueError('Duplicated trigger')
        seen.add(key)
        values = [int(r[f]) for f in audit.ACTIONS[:-1]]
        groups[k,scene].append((*values,float(r['readout_ms'])))
        groups[k,'all'].append((*values,float(r['readout_ms'])))
    if len(seen)!=276:
        raise ValueError('Missing movement windows')
    result = {}
    for (k,scope),rows in sorted(groups.items()):
        data = np.array(rows)
        result[scope,k*.5] = (len(rows),),np.r_[data[:,:-1].sum(0),np.median(data[:,-1])]
    return result


def region_counts(path,tables):
    groups = defaultdict(list)
    seen = set()
    for r in stats.read(path/'impact.csv.gz'):
        s,i,k = key = frame(r)
        a,area = r['method'],r['area']
        values = [int(r[f]) for f in audit.IMPACT]
        n,changed,fixed,hurt,other,added,bad_air,removed,base,short,actual = values
        if ((key,a,area) in seen or changed!=fixed+hurt+other or short+fixed-hurt!=actual
            or any(not 0<=x<=n for x in values) or a not in audit.ARMS or area not in audit.AREAS):
            raise ValueError('Inconsistent region accounting')
        if area=='all':
            cm = tables[key][a]
            if cm.sum()!=n or cm.trace()!=actual or tables[key]['short'].trace()!=short:
                raise ValueError('Accuracy does not match confusion')
        if a in audit.reveal.RULES and (removed or
            (area in ('incoming','overlap','same_voxel','remains') and changed)):
            raise ValueError('Movement guard broken')
        seen.add((key,a,area))
        groups['all',k*.5,area,a].append(values)
        groups[s,k*.5,area,a].append(values)
    if len(seen)!=276*len(audit.ARMS)*len(audit.AREAS):
        raise ValueError('Missing regions')
    return {k:((len(v),),np.sum(v,0)) for k,v in groups.items()}


def event_counts(study,path,seed):
    keys = ('columns','hit','body','joint')
    ref = {}
    for r in stats.read(study/'scores'/f'seed_{seed}'/'events.csv.gz'):
        if r['population']!='all' or r['origin']=='before' or int(r['lead']) not in (1,2):
            continue
        key = r['scene'],r['track'],r['kind'],r['group'],int(r['lead']),r['origin'],r['method']
        ref[key] = tuple(int(r[f]) for f in keys)
    n = len(ref)
    groups = defaultdict(list)
    seen = set()
    for r in stats.read(path/'events.csv.gz'):
        s,i,h = frame(r)
        method = r['method']
        key = s,r['track'],r['kind'],r['group'],h,r['origin'],method
        if key in seen or method not in audit.ARMS:
            raise ValueError('Duplicate or unknown event')
        seen.add(key)
        if method in ('still','short') and ref.pop(key)!=tuple(int(r[f]) for f in keys):
            raise ValueError('Original event count changed')
        vals = np.array([int(r[f]) for f in audit.FLOOR])
        if vals.min()<0 or vals.max()>vals[0] or not vals[0]:
            raise ValueError('Invalid paired event')
        groups[h*.5,r['origin'],r['kind'],method].append((r,vals))
    if ref or len(seen)*2!=n*len(audit.ARMS):
        raise ValueError('Incomplete original event checks')
    data = {}
    for key,rows in groups.items():
        ids,values = zip(*rows)
        matrix = np.array(values)
        info,v = earlier.balance(ids,matrix[:,0],matrix[:,1:],{s:s for s in stats.SCENES})
        for weight in ('track','scene','column'):
            data[(*key,weight)] = info,100*v[weight]
        data[(*key,'raw')] = info,matrix[:,1:].sum(0)
    return data,n


def combined(a,b):
    if a.keys()!=b.keys():
        raise ValueError('Different report groups')
    for key,(info,x) in sorted(a.items()):
        if b[key][0]!=info:
            raise ValueError('Different support between seeds')
        y = b[key][1]
        for seed,v in ((0,x),(1,y),('avg',.5*(x+y))):
            yield (seed,*key,*info,*np.round(v,9))


def run(root,study):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    totals,actions,impact,events = [],[],[],[]
    verified = {}
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,earlier.__file__)}
    for seed in (0,1):
        path = root/'scores'/f'seed_{seed}'
        meta = audit.checked(path)
        source = root.parent/'v174'/'reflect'
        data = check_cm(source,path,seed,meta['checkpoint'])
        totals.append(global_tables(data))
        actions.append(action_rows(path))
        impact.append(region_counts(path,data))
        older = study/'scores'/f'seed_{seed}'
        audit.checked(older)
        tables,verified[seed] = event_counts(study,path,seed)
        events.append(tables)
        for p in (path/'run.json',older/'run.json'):
            inputs[str(p)] = stats.digest(p)
    fields = (*TAGS,*GLOBAL,*(f'vs_{ref}_{key}' for ref in ('still','short') for key in CHANGED))
    out.mkdir(parents=True)
    measures = list(global_rows(totals))
    for group,keep in (('predictions',audit.ARMS),('ceilings',audit.BOUNDS)):
        stats.write(out/(group+'.csv.gz'),fields,(r for r in measures if r[3] in keep))
    stats.write(out/'overall.csv',fields,(r for r in measures if r[1]=='all'))
    stats.write(out/'actions.csv',('seed','scope','lead','windows',*audit.ACTIONS),combined(*actions))
    stats.write(out/'regions.csv.gz',('seed','scope','lead','area','method','windows',*audit.IMPACT),combined(*impact))
    stats.write(out/'ground.csv',('seed','lead','origin','kind','method','weight',*earlier.SUMMARY,
                                   *audit.FLOOR[1:]),combined(*events))
    info = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
         verified_original_events=verified,original_control_windows=276*2*2,
         seeds=2,methods=audit.ARMS,privileged=audit.BOUNDS,reference='short')
    (out/'checks.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('verified events',verified,'global groups',len(measures),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v198'))
    cli.add_argument('--study',type=Path,default=Path('experiment_reports/v190'))
    opt = cli.parse_args()
    run(opt.root,opt.study)
