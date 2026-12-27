"""Audit full fixed_flux counts, trajectory weights, and measured stream overheads."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import summarize_v169 as stats


SCENES = tuple('scene-'+n for n in ('0061','0655','0757','1077','1094','1100'))
ARMS = ('short','verify_one')
MODES = ('still',*(arm+'_'+s for arm in ARMS for s in ('forward','reverse','unsigned')))
GLOBAL = (*stats.GLOBAL,'car_tp','car_fp','car_fn','ped_tp','ped_fp','ped_fn')
TRACK = ('scene','anchor','step','track','cls','status','target','entered','vacated')
TIMES = ('descriptor_ms','component_ms','match_ms','verification_ms',
         'component_bytes','index_bytes','peak_bytes','short_forward_ms','verify_one_forward_ms')


def load_fold(root,fold,seed):
    path = root/f'{fold}_{seed}'
    source = root.parent.parent/f'v130_spatial_{fold}_{seed}'
    meta = json.loads((path/'run.json').read_text())
    if (meta['seed']!=seed or meta['fold']!=fold or meta['threads']!=1 or
            any(stats.digest(path/p)!=h for p,h in meta['outputs'].items()) or
            any(stats.digest(Path(p))!=h for p,h in meta['inputs'].items())):
        raise ValueError('Changed code, archive, or replay')
    with np.load(source/'counts.npz',allow_pickle=False) as z:
        baseline = z['hist'][:,0]
    ref = {int(r['anchor']):cm for r,cm in zip(stats.read(source/'frames.csv'),baseline)}
    hist = defaultdict(dict)
    for r in stats.read(path/'counts.csv.gz'):
        key = (r['scene'],int(r['anchor']),int(r['step']))
        if int(r['seed'])!=seed or r['method'] in hist[key]:
            raise ValueError('Invalid duplicate')
        hist[key][r['method']] = np.asarray([int(r[k]) for k in stats.CM],np.int64).reshape(18,18)
    if len(hist)!=2*len(ref):
        raise ValueError('Incomplete replay')
    for (scene,i,k),by in hist.items():
        if (i not in ref or set(by)!=set(MODES) or k not in (1,2)
           or (k==1 and not np.array_equal(by['still'],ref[i]))
           or any(not np.array_equal(cm.sum(1),by['still'].sum(1)) for cm in by.values())):
            raise ValueError('Mismatch in reference, method, or masking')
    tracks = []
    for r in stats.read(path/'tracks.csv.gz'):
        q = {k:(r[k] if k in ('status','scene','track') else int(r[k])) for k in TRACK}
        if (q['scene'],q['anchor'],q['step']) not in hist:
            raise ValueError('Trajectory outside scored stream')
        x = np.array([[int(r[m+'_hit']),int(r[m+'_stale'])] for m in MODES])
        if x.min()<0 or np.any(x[:,0]>q['target']+q['entered']) or np.any(x[:,1]>q['vacated']):
            raise ValueError('Inconsistent track count')
        tracks.append(dict(q,scores=x))
    timing = list(stats.read(path/'frames.csv'))
    if len(tracks)!=meta['track_windows'] or len(timing)!=len(hist):
        raise ValueError('Incomplete replay timing or tracks')
    return hist,tracks,timing,meta


def global_scores(cm):
    def counts(c):
        return cm[c,c],cm[:,c].sum()-cm[c,c],cm[c].sum()-cm[c,c]
    return np.r_[100*stats.global_metrics(cm),counts(4),counts(7)]


def collect(hist,tracks):
    total,group = {},{}
    for k in (1,2):
        for scope,include in stats.scopes(SCENES):
            selected = [v for (scene,i,t),v in hist.items() if t==k and scene in include]
            for name in MODES:
                cm = sum(r[name] for r in selected)
                total[k*.5,scope,name] = (len(selected),cm.sum()),global_scores(cm)
        for c,moving in product((4,7),(True,False)):
            rows = [r for r in tracks if (r['step'],r['cls'],bool(r['entered']))==(k,c,moving)]
            x = np.stack([r['scores'] for r in rows])
            h = x[:,:,0]/np.array([r['target']+r['entered'] for r in rows])[:,None]
            if moving:
                z = x[:,:,1]/np.array([r['vacated'] for r in rows])[:,None]
                metrics = ('entered','vacated','joint')
                values = np.stack([h,z,h*(1-z)],axis=2)
            else:
                metrics = ('static',)
                values = h[:,:,None]
            for (scope,weight),(support,v) in stats.balance(rows,values,SCENES).items():
                for method,score in zip(MODES,v):
                    for metric,val in zip(metrics,score):
                        group[k*.5,c,scope,weight,method,metric] = support,np.array([100*val])
    return total,group


def rows(data):
    if set(data[0])!=set(data[1]):
        raise ValueError('Seed grouping differs')
    for key in sorted(data[0]):
        a,x = data[0][key]
        b,y = data[1][key]
        if a!=b:
            raise ValueError('Unequal support')
        for s,vals in ((0,x),(1,y),('avg',.5*(x+y))):
            yield (s,*key,*a,*[round(v,9) for v in vals])


def timing_summary(timing):
    first = [r for r in timing if int(r['step'])==1]
    if len(first)!=412:
        raise ValueError('Incomplete timing')
    result = {}
    for key in TIMES:
        selected = timing if key.endswith('_forward_ms') else first
        x = np.asarray([float(r[key]) for r in selected])
        result[key] = dict(mean=x.mean(),median=np.median(x),p90=np.percentile(x,90),maximum=x.max())
    for arm in ARMS:
        mass = [float(r[arm+'_mass']) for r in timing]
        result[arm+'_mass'] = sum(mass)
        result[arm+'_max_spread'] = max(float(r[arm+'_spread']) for r in timing)
    return result


def run(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    totals,groups,timing = {},{},[]
    support,labels = None,None
    inputs = {}
    checked = 0
    for seed in (0,1):
        hist,tracks = {},[]
        for fold in ('A','B','C'):
            part,boxes,t,meta = load_fold(root,fold,seed)
            p = root/f'{fold}_{seed}'/'run.json'
            inputs[str(p)] = stats.digest(p)
            hist.update(part)
            tracks.extend(boxes)
            timing.extend(t)
            checked += meta['checks']
        if Counter(k[2] for k in hist)!={1:206,2:206}:
            raise ValueError('Unexpected temporal coverage')
        ids = [tuple(r[k] for k in TRACK) for r in tracks]
        actual = {k:v['still'].sum(1).tolist() for k,v in hist.items()}
        if seed==0:
            support,labels = ids,actual
        if support!=ids or actual!=labels or len(set(ids))!=len(ids):
            raise ValueError('Unmatched labels or instance identity')
        totals[seed],groups[seed] = collect(hist,tracks)
    out.mkdir(parents=True)
    header = ('seed','seconds','scope','method','frames','voxels',*GLOBAL)
    regions = ('seed','seconds','class','scope','weight','method','metric','scenes','tracks',
               'observations','target','entered','vacated','percent')
    stats.write(out/'metrics.csv.gz',header,rows(totals))
    stats.write(out/'overall.csv',header,(r for r in rows(totals) if r[2]=='all'))
    stats.write(out/'regions.csv.gz',regions,rows(groups))
    stats.write(out/'motion.csv',regions,(r for r in rows(groups) if r[0]=='avg' and r[3]=='all'))
    report = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
        script=stats.digest(Path(__file__)),matched_half_second_frames=412,head_checks=checked,
        track_observations_per_seed=len(support),timing=timing_summary(timing))
    (out/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('verified',checked,'track windows',len(support))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v174/full'))
    run(cli.parse_args().root)
