"""Verify repeated motion permutations and summarize all held-out frames."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import summarize_v182 as primary

stats,early = primary.stats,primary.earlier
DRAWS = (18200,18201,18202)
ARMS = ('short','value','protect')
METHODS = ('still',*(a+'_'+s for a in ARMS for s in ('own','other')))
SUPPORT = ('eligible','matched','positive','natural_mass','common_mass',
           'unique_receivers','distinct_cars','same_car','unresolved','distinct_mass')
TARGET = ('car_entered','car_stale','car_joint','car_static',
          'ped_entered','ped_stale','ped_joint','ped_static')


def verified(root,seed,fold):
    folder = root/'swap'/f'{fold}_{seed}'
    baseline = root/'held'/f'{fold}_{seed}'
    src = primary.checked(folder,'run.json')
    ref = primary.checked(baseline,'run.json')
    if (src['seed']!=seed or src['fold']!=fold or src['draws']!=list(DRAWS)
        or src['held']!=ref['held']):
        raise ValueError('Wrong fold')
    cm = {}
    prior = {(r['scene'],int(r['anchor']),int(r['step'])):
             np.array([int(r[q]) for q in stats.CM]).reshape(18,18)
             for r in stats.read(baseline/'counts.csv.gz') if r['method']=='still'}
    for r in stats.read(folder/'counts.csv.gz'):
        draw = int(r['draw'])
        frame = r['scene'],int(r['anchor']),int(r['step'])
        method = r['method']
        key = (draw,*frame,method)
        actual = np.array([int(r[q]) for q in stats.CM]).reshape(18,18)
        if (key in cm or draw not in DRAWS or method not in METHODS or frame not in prior
            or not np.array_equal(actual.sum(1),prior[frame].sum(1))
            or (method=='still' and not np.array_equal(actual,prior[frame]))):
            raise ValueError('Unmatched confusion matrix')
        cm[key] = actual
    if len(cm)!=len(DRAWS)*len(METHODS)*len(prior):
        raise ValueError('Missing method or draw')
    refrows = list(stats.read(baseline/'tracks.csv.gz'))
    boxes = defaultdict(list)
    for r in stats.read(folder/'tracks.csv.gz'):
        draw = int(r['draw'])
        refrow = refrows[len(boxes[draw])]
        if draw not in DRAWS or any(int(float(refrow[k]))!=int(r[k]) if k.startswith('still') else refrow[k]!=r[k]
                                    for k in (*primary.TRACK,'still_hit','still_stale')):
            raise ValueError('Unmatched baseline trajectory')
        q = {k:(r[k] if k in ('scene','track','status') else int(r[k])) for k in primary.TRACK}
        rates = np.array([[int(r[name+'_'+f]) for f in ('hit','stale')] for name in METHODS])
        if rates.min()<0 or np.any(rates>[q['target']+q['entered'],q['vacated']]):
            raise ValueError('Bad rates')
        h,z = rates[:,0]/(q['target']+q['entered']),rates[:,1]/max(1,q['vacated'])
        boxes[draw].append(dict(q,x=np.stack([h,z,h*(1-z)],axis=1)))
    if any(len(boxes[draw])!=len(refrows) for draw in DRAWS):
        raise ValueError('Missing trajectory')
    support = {}
    for r in stats.read(folder/'support.csv.gz'):
        draw = int(r['draw'])
        frame = r['scene'],int(r['anchor']),int(r['step'])
        method = r['method']
        key = (draw,*frame,method)
        x = np.array([float(r[f]) for f in SUPPORT])
        total,count,used,before,mass,receivers,different,same,unknown,confirmed = x
        if (key in support or frame not in prior or draw not in DRAWS or method not in ARMS
            or not 0<=used<=count<=total or not 0<=different+same<=receivers<=used
            or not 0<=confirmed<=mass<=before+1.e-5 or different+same+unknown!=used):
            raise ValueError('Bad movement support')
        if not used:
            for side in ('own','other'):
                if not np.array_equal(cm[(draw,*frame,method+'_'+side)],prior[frame]):
                    raise ValueError('Unmatched groups did not stay still')
        support[key] = np.r_[1.,float(used>0),x]
    if len(support)!=len(DRAWS)*len(ARMS)*len(prior):
        raise ValueError('Missing eligibility rows')
    return cm,boxes,support


def collect(root,seed,inputs):
    hist,tracks,admitted = {},defaultdict(list),{}
    for fold in 'ABC':
        cm,boxes,support = verified(root,seed,fold)
        path = root/'swap'/f'{fold}_{seed}'/'run.json'
        inputs[str(path)] = stats.digest(path)
        if set(hist)&set(cm) or set(admitted)&set(support):
            raise ValueError('Repeated fold')
        hist.update(cm)
        admitted.update(support)
        for draw,rows in boxes.items():
            tracks[draw].extend(rows)
    if Counter(key[3] for key in hist)!={k:206*len(DRAWS)*len(METHODS) for k in (1,2)}:
        raise ValueError('Unexpected number of anchors')
    scores,regional,support = {},{},{}
    for draw,k in product(DRAWS,(1,2)):
        rows = [r for r in tracks[draw] if r['step']==k]
        for arm in ARMS:
            support[draw,k*.5,arm] = sum(v for (d,s,i,step,a),v in admitted.items()
                                        if (d,step,a)==(draw,k,arm))
        for scope,include in stats.scopes(early.SCENES):
            for method in METHODS:
                cm = sum(v for (d,scene,i,h,a),v in hist.items()
                         if scene in include and (d,h,a)==(draw,k,method))
                scores[draw,k*.5,scope,method] = early.global_scores(cm)
        for c,moving in product((4,7),(True,False)):
            chosen = [r for r in rows if r['cls']==c and bool(r['entered'])==moving]
            x = np.stack([r['x'] for r in chosen])
            measured = stats.balance(chosen,x,early.SCENES)
            prefix = 'car_' if c==4 else 'ped_'
            for weight in ('track','scene'):
                _,rates = measured['all',weight]
                fields = ('entered','stale','joint') if moving else ('static',)
                for method,a in zip(METHODS,rates):
                    for name,val in zip(fields,a):
                        regional[draw,k*.5,weight,method,prefix+name] = 100*val
    regions = {}
    for draw,k,weight,method in product(DRAWS,(.5,1.),('track','scene'),METHODS):
        key = (draw,k,weight,method)
        regions[key] = np.array([regional[key+(name,)] for name in TARGET])
    return scores,regions,support


def paired(a,b):
    if set(a)!=set(b):
        raise ValueError('Missing seed')
    out = {}
    for key in a:
        for seed,x in ((0,a[key]),(1,b[key]),('avg',.5*(a[key]+b[key]))):
            out[(seed,*key)] = x
    for key in list(out):
        seed,draw,*rest = key
        if draw==DRAWS[0]:
            out[(seed,'avg',*rest)] = np.mean([out[(seed,d,*rest)] for d in DRAWS],0)
    for key in sorted(out,key=lambda t:tuple(map(str,t))):
        yield (*key,*np.round(out[key],9))


def run(root):
    output = root/'swap'/'summary'
    if output.exists():
        raise FileExistsError(output)
    inputs = {}
    a,b = [collect(root,s,inputs) for s in (0,1)]
    scores,groups,support = [list(paired(x,y)) for x,y in zip(a,b)]
    output.mkdir(parents=True)
    common = ('seed','draw','seconds')
    stats.write(output/'metrics.csv.gz',(*common,'scope','method',*early.GLOBAL),scores)
    stats.write(output/'regions.csv',(*common,'weight','method',*TARGET),groups)
    stats.write(output/'coverage.csv',(*common,'method','frames','with_transfer',*SUPPORT),support)
    fields = (*early.GLOBAL,*TARGET)
    totals = {(r[0],r[1],r[2],r[4]):np.array(r[5:]) for r in scores if r[3]=='all'}
    tracks = {(r[0],r[1],r[2],r[4]):np.array(r[5:]) for r in groups if r[3]=='track'}
    rows = []
    for s,draw,k,a in product((0,1,'avg'),(*DRAWS,'avg'),(.5,1.),ARMS):
        def values(key):
            index = (s,draw,k,key)
            return np.r_[totals[index],tracks[index]]
        still = values('still')
        own,other = values(a+'_own'),values(a+'_other')
        rows.extend((s,draw,k,a,name,*np.round(v,9)) for name,v in
             (('own-still',own-still),('other-still',other-still),('own-other',own-other)))
    columns = (*common,'method','comparison',*fields)
    stats.write(output/'changes.csv',columns,rows)
    stats.write(output/'overall.csv',columns,(r for r in rows if r[:2]==('avg','avg')))
    meta = dict(inputs=inputs,script=stats.digest(Path(__file__)),draws=DRAWS,
                outputs={p.name:stats.digest(p) for p in sorted(output.iterdir())})
    (output/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('checked',len(scores),'global and',len(groups),'regional comparisons')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v182'))
    run(parser.parse_args().root)
