"""Cross-check all baseline RGB counts and tabulate frozen two-frame displacement."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import report_v174 as full
from tools.eval import summarize_v169 as stats


METHODS = ('still','forward','reverse','unsigned')
ALL = (*METHODS,'short')
PAIR = ('entered_hit','entered_occupied','vacated_occupied','vacated_hit','joint')
STATIC = ('target_hit','target_occupied')
TRACK = ('scene','anchor','target_frame','step','track','cls','status','static',*stats.REGIONS)
TIMES = ('encode_ms','normalize_ms','prepare_ms','extra_bytes','match_ms',
         *(f'forward_ms_{k}' for k in range(1,5)))


def route(mode,k):
    if mode not in ALL or k not in range(5):
        raise ValueError('Missing route or horizon')
    if not k or (mode=='short' and k>2):
        return 'still'
    return 'forward' if mode=='short' else mode


def horizons(original):
    out = {}
    for scope in {q[0] for q in original}:
        for arm in ALL:
            forecast = []
            support = []
            for k in range(5):
                info,x = original[scope,k*.5,route(arm,k)]
                out[scope,k*.5,arm] = info,x
                if k:
                    support.append(info)
                    forecast.append(x)
            # Average four scores at their own operating points. Count
            # fields are per-horizon means, not pooled confusion metrics.
            out[scope,'future',arm] = tuple(map(sum,zip(*support))),np.mean(forecast,axis=0)
    return out


def regions(r,arm,paired):
    def ratio(region,field):
        return r[f'{region}_{arm}_{field}']/r[region]
    if not paired:
        return np.array([ratio('target','hit'),ratio('target','occupied')])
    h,p = ratio('entered','hit'),ratio('entered','occupied')
    z,w = ratio('vacated','occupied'),ratio('vacated','hit')
    return np.array([h,p,z,w,h*(1-z)])


def matrices(folder,reference):
    baseline = stats.read_cm(reference/'counts.csv.gz')['natural']
    hist = defaultdict(dict)
    for row in stats.read(folder/'counts.csv.gz'):
        i = (row['scene'],int(row['anchor']),int(row['target_frame']),int(row['step']))
        method = row['method']
        if method in hist[i] or i not in baseline:
            raise ValueError('Unexpected frame')
        values = np.asarray([int(row[k]) for k in stats.CM]).reshape(18,18)
        if not np.array_equal(values.sum(1),baseline[i].sum(1)) or values.min()<0:
            raise ValueError('Different visible support')
        if (not i[-1] or method=='still') and not np.array_equal(values,baseline[i]):
            raise ValueError('Unmatched baseline or change at 3D')
        hist[i][method] = values
    if set(hist)!=set(baseline) or any(set(v)!=set(METHODS) for v in hist.values()):
        raise ValueError('Incomplete horizons')
    views = {}
    for scope,keep in stats.scopes(stats.SCENES):
        for k in range(5):
            frames = [v for i,v in hist.items() if i[0] in keep and i[3]==k]
            for arm in METHODS:
                cm = sum(v[arm] for v in frames)
                views[scope,.5*k,arm] = (len(frames),int(cm.sum())),full.global_scores(cm)
    return horizons(views)


def read_values(folder,reference):
    overlap = json.loads((reference.parent/'overlap.json').read_text())['rows']
    ref = list(stats.read(reference/'instances.csv.gz'))
    records = []
    for j,row in enumerate(stats.read(folder/'tracks.csv.gz')):
        if any(row[k]!=ref[j][k] for k in TRACK):
            raise ValueError('Lost track identity')
        r = {k:v if k in ('scene','track','status') else int(v) for k,v in row.items()}
        for area,method in product(stats.REGIONS,METHODS):
            key = area+'_'+method+'_'
            h,p = r[key+'hit'],r[key+'occupied']
            if not 0<=h<=p<=r[area]:
                raise ValueError('Invalid instance rate')
            if method=='still' or not r['step']:
                original = ref[j]
                if any(row[key+f]!=original[area+'_natural_'+f] for f in ('hit','occupied')):
                    raise ValueError('Changed original labels')
        records.append(r)
    if len(records)!=len(ref):
        raise ValueError('Missing instance')
    stats.mark_aliases(records,overlap)
    return records


def motion(records):
    result = {}
    for k,c,moving in product(range(1,5),(4,7),(True,False)):
        chosen = [r for r in records if r['step']==k and r['cls']==c and
                  (stats.paired(r) if moving else r['static'])]
        if not chosen:
            continue
        x = np.stack([[regions(r,route(method,k),moving) for method in ALL] for r in chosen])
        for (scope,weight),(info,values) in stats.balance(chosen,x).items():
            for method,data in zip(ALL,values):
                for name,val in zip(PAIR if moving else STATIC,data):
                    result[scope,k*.5,c,weight,method,name] = info,np.array([100*val])
    return result


def verify_regions(scores,seed,reference):
    n = 0
    for group,metrics in (('pair',PAIR),('static',STATIC)):
        for r in stats.read(reference/'reference'/(group+'.csv.gz')):
            if r['seed']!=str(seed) or r['gate']!='natural':
                continue
            for metric in metrics:
                key = r['scope'],float(r['seconds']),int(r['class']),r['weight'],'still',metric
                info,x = scores[key]
                if info!=tuple(int(r[f]) for f in ('scenes','tracks','observations','target','entered','vacated')):
                    raise ValueError('Support inconsistent with v169')
                if abs(x[0]-float(r[metric]))>1.e-6:
                    raise ValueError('Baseline metric disagrees with v169')
                n += 1
    if n*len(ALL)!=len(scores):
        raise ValueError('Incomplete cross-check')
    return n


def pooled(source):
    if set(source[0])!=set(source[1]):
        raise ValueError('Missing seed')
    for key in sorted(source[0],key=lambda x:tuple(map(str,x))):
        support,x = source[0][key]
        other,y = source[1][key]
        if support!=other:
            raise ValueError('Unequal seed support')
        for s,xs in ((0,x),(1,y),('avg',.5*(x+y))):
            yield (s,*key,*support,*[round(v,9) for v in xs])


def elapsed(timing):
    if len(timing)!=324 or sum(bool(r['match_ms']) for r in timing)!=276:
        raise ValueError('Incomplete stream timing')
    summary = {}
    for key in TIMES:
        values = np.asarray([float(r[key]) for r in timing if r[key]!=''])
        summary[key] = dict(mean=values.mean(),median=np.median(values),p90=np.percentile(values,90),
                            maximum=values.max())
    for k in range(1,5):
        summary['spread_'+str(k)] = max(float(r['spread_'+str(k)]) for r in timing if r['match_ms'])
    return summary


def run(root,reference):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    globals_,groups,timing,inputs = {},{},[],{}
    n = 0
    for seed in (0,1):
        folder = root/f'seed_{seed}'
        src = reference/f'reflect_{seed}'
        meta = json.loads((folder/'run.json').read_text())
        baseline = json.loads((src/'run.json').read_text())
        if (meta['seed']!=seed or meta['checkpoint']!=baseline['sha256'] or
            meta['support']!=baseline['support_sha256'] or meta['threads']!=1
            or any(stats.digest(Path(p))!=v for p,v in meta['inputs'].items())
            or any(stats.digest(folder/p)!=v for p,v in meta['outputs'].items())):
            raise ValueError('Unmatched source or replay archive')
        for p in (folder/'run.json',src/'run.json',reference/'reference'/'checks.json'):
            inputs[str(p)] = stats.digest(p)
        globals_[seed] = matrices(folder,src)
        groups[seed] = motion(read_values(folder,src))
        timing.extend(stats.read(folder/'timing.csv'))
        n += verify_regions(groups[seed],seed,reference)
    header = ('seed','scope','seconds','method','frames','voxels',*full.GLOBAL)
    columns = ('seed','scope','seconds','class','weight','method','metric','scenes','tracks',
               'observations','target','entered','vacated','percent')
    out.mkdir(exist_ok=False)
    stats.write(out/'metrics.csv.gz',header,pooled(globals_))
    stats.write(out/'overall.csv',header,(r for r in pooled(globals_) if r[1]=='all'))
    stats.write(out/'motion.csv.gz',columns,pooled(groups))
    stats.write(out/'regions.csv',columns,(r for r in pooled(groups) if r[0]=='avg' and r[1]=='all'))
    report = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in out.iterdir()},
                  script=stats.digest(Path(__file__)),timing=elapsed(timing),v169_metrics_verified=n)
    (out/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('verified',n,'baseline region scores')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v174/reflect'))
    cli.add_argument('--reference',type=Path,default=Path('experiment_reports/v169'))
    args = cli.parse_args()
    run(args.root,args.reference)
