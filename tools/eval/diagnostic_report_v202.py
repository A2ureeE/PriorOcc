"""Pool the same held-out v202 diagnostics by site, trajectory and scene."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import diagnose_v202 as mod
from tools.eval import report_v190 as earlier

stats = mod.stats
EVENTS = ('sites','still_stale','short_stale','newly_cleared','newly_blocked')
TAGS = ('seed','scope','step','paired','weight','scenes','tracks','observations','sites')


def identity(r):
    return r['scene'],int(r['anchor']),int(r['step']),r['track'],int(r['paired'])


def support(source):
    checks = {}
    for r in stats.read(source):
        if r['cls']!='4' or r['status']!='moving' or r['step'] not in ('1','2'):
            continue
        key = identity(r)[:-1]
        for paired,f in enumerate(('all_vacated','vacated')):
            n = int(r[f])
            if n and (not paired or int(r['paired'])):
                if (*key,paired) in checks:
                    raise ValueError('Repeated vacancy reference')
                checks[(*key,paired)] = n
    return checks


def load(root,reference,seed,inputs):
    expected = dict(reference)
    events,frames,regions = [],[],0
    for name,scenes in mod.m.FOLDS.items():
        folder = root/f'{name}_{seed}'
        p = folder/'run.json'
        meta = json.loads(p.read_text())
        if (meta['fold']!=name or meta['seed']!=seed or meta['threads']!=1 or
            sorted(meta['held'])!=sorted(scenes) or set(meta['training'])&set(scenes) or
            any(stats.digest(Path(k))!=v for k,v in meta['inputs'].items()) or
            any(stats.digest(folder/k)!=v for k,v in meta['outputs'].items())):
            raise ValueError('Unverified source or split')
        inputs[str(p)] = stats.digest(p)
        frames.extend(meta['anchors'])
        regions += meta['original_tracks']
        rows = list(stats.read(folder/'residues.csv.gz'))
        if len(rows)!=meta['rows'] or meta['original_confusions']!=4*len(meta['anchors']):
            raise ValueError('Incomplete diagnostics')
        for r in rows:
            q = {k:(v if k in ('scene','track') else int(v)) for k,v in r.items()}
            n = expected.pop(identity(q))
            stale = q['short_stale']
            if (q['scene'] not in scenes or q['anchor'] not in meta['anchors'] or q['sites']!=n or
                q['still_stale']-q['newly_cleared']+q['newly_blocked']!=stale or
                any(not 0<=q[k]<=n for k in EVENTS) or any(not 0<=q[k]<=stale for k in mod.COUNTS) or
                any(sum(q[k] for k in part)!=stale for part in (mod.STAGES,mod.CAUSES,('old_car','other_class')))):
                raise ValueError('Contradictory source, stage or cause')
            events.append(q)
    if expected or len(frames)!=206 or len(set(frames))!=206:
        raise ValueError('Unmatched diagnostic coverage')
    return events,regions


def summarize(events):
    grouped = defaultdict(list)
    for r in events:
        for scope in ('all',r['scene']):
            grouped[scope,r['step'],r['paired']].append(r)
    charge,condition = {},{}
    for key,rows in sorted(grouped.items()):
        for field,names,out in (('sites',EVENTS[1:],charge),('short_stale',mod.COUNTS,condition)):
            subset = [r for r in rows if r[field]]
            if not subset:
                continue
            n = np.array([r[field] for r in subset])
            values = np.array([[r[k] for k in names] for r in subset])
            raw,x = earlier.balance(subset,n,values,{s:s for s in mod.m.SCENES})
            info = raw[:1]+raw[2:]
            for weight in ('column','track','scene'):
                out[(*key,'voxel' if weight=='column' else weight)] = info,100*x[weight]
            out[(*key,'raw')] = info,values.sum(0)
    return charge,condition


def combine(left,right):
    """An event without any residual is excluded from conditional denominators.

    Counts in the 'avg' rows are means across seeds here. The per-seed
    residual support differs even though all original vacancies are shared.
    """
    for key in sorted(set(left)|set(right)):
        for seed,data in enumerate((left,right)):
            if key in data:
                info,x = data[key]
                yield (seed,*key,*info,*np.round(x,8))
        if key in left and key in right:
            i,x = left[key]
            j,y = right[key]
            yield ('avg',*key,*np.mean([i,j],axis=0),*np.round(.5*(x+y),8))


def run(root):
    folder = root/'diagnostic_summary'
    if folder.exists():
        raise FileExistsError(folder)
    source = root.parent/'v169'/'reach'/'support.csv.gz'
    reference = support(source)
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,earlier.__file__,source)}
    summaries,checks = [],[]
    for seed in range(2):
        rows,n = load(root/'diagnostic',reference,seed,inputs)
        summaries.append(summarize(rows))
        checks.append(n)
    folder.mkdir(parents=True)
    for j,(name,fields) in enumerate((('vacancies',EVENTS[1:]),('residuals',mod.COUNTS))):
        header = TAGS if not j else (*TAGS[:-1],'residuals')
        stats.write(folder/(name+'.csv'),(*header,*fields),combine(summaries[0][j],summaries[1][j]))
    manifest = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(folder.iterdir())},
           v174_track_rows=checks,v174_confusions=206*2*2*2,groups_per_seed=len(reference))
    (folder/'checks.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('verified',len(reference),'groups per seed and',sum(checks),'original track windows')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202'))
    run(cli.parse_args().root)
