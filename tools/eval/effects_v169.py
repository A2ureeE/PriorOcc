"""Partition visible motion support and check the exact sources of joint differences."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import summarize_v169 as s


AREAS = ('paired_entered','other_entered','paired_vacated','other_vacated','persistent')


def decompose(a,b):
    """Separate occupancy proposals, wrong class, stale class and stale other."""
    h,p,r,z = a[:,:4].T
    h0,p0,r0,z0 = b[:,:4].T
    gain,cost = 1-.5*(r+r0),.5*(h+h0)
    result = np.column_stack([(p-p0)*gain,((h-h0)-(p-p0))*gain,
                              -(z-z0)*cost,((z-z0)-(r-r0))*cost])
    if not np.allclose(result.sum(1),a[:,4]-b[:,4],atol=1.e-12,rtol=0):
        raise ValueError('Joint component mismatch')
    return result


def eligible(r,area):
    if r['status']!='moving' or r.get('alias'):
        return False
    if area=='persistent':
        return 0<r['entered']<r['target']
    tag,side = area.split('_')
    return r[side]>0 and (tag=='paired')==s.paired(r)


def count(r,area):
    return r['target']-r['entered'] if area=='persistent' else r[area.split('_')[1]]


def rates(r,area):
    def numerator(field):
        def get(region):
            return r[region+'_natural_'+field]
        if area=='persistent':
            return get('target')-get('entered')
        return get(area.split('_')[1])
    x = np.array([numerator('hit'),numerator('occupied')])/count(r,area)
    if not 0<=x[0]<=x[1]<=1:
        raise ValueError('Region is not nested')
    return x


def drop_one(rows,delta):
    by = defaultdict(list)
    for r,x in zip(rows,delta):
        by[r['scene'],r['track']].append(x)
    x = np.asarray([np.mean(v) for v in by.values()])
    if len(x)<2:
        raise ValueError('Need two tracks')
    leave = (x.sum()-x)/(len(x)-1)
    return (len(x),int((x>1.e-10).sum()),int((x< -1.e-10).sum()),int((abs(x)<=1.e-10).sum()),
            x.mean(),np.median(x),leave.min(),leave.max())


def records(path,overlap):
    boxes = []
    for record in s.read(path):
        r = {k:(v if k in ('scene','track','status') else int(v)) for k,v in record.items()}
        if r['step']==4:
            boxes.append(r)
    s.mark_aliases(boxes,[r for r in overlap if r['step']==4])
    return boxes


def support(boxes):
    return [(r['scene'],r['track'],r['anchor'],r['cls'],r['status'],
             r['entered'],r['target'],r['vacated']) for r in boxes]


def measurements(data):
    four,ranges = [],[]
    strata = {}
    for c in (4,7):
        first = data['reflect',0]
        body = [j for j,r in enumerate(first) if r['cls']==c and s.paired(r)]
        rows = [first[j] for j in body]
        models = ('reflect','paired','unpaired')
        for name,seed,area in product(models,(0,1),AREAS):
            items = [r for r in data[name,seed] if r['cls']==c and eligible(r,area)]
            values = np.stack([rates(r,area) for r in items])
            q = np.asarray([count(r,area) for r in items])
            balanced = s.balance(items,values)
            by = {weight:balanced['all',weight][1] for weight in s.WEIGHTS}
            by['voxel'] = np.average(values,weights=q,axis=0)
            for tag,x in by.items():
                strata[name,seed,c,area,tag] = (*balanced['all','track'][0][:3],q.sum()),x
        for gate,(a,b) in product(s.GATES,s.DIFFS):
            estimates = {}
            for seed in (0,1):
                x = np.stack([s.pair(data[a,seed][j],gate) for j in body])
                y = np.stack([s.pair(data[b,seed][j],gate) for j in body])
                estimates[seed] = np.column_stack((decompose(x,y),x[:,4]-y[:,4]))
            estimates['avg'] = .5*(estimates[0]+estimates[1])
            for seed,v in estimates.items():
                label = (a+'-'+b,seed,c,gate)
                ranges.append((*label,*drop_one(rows,100*v[:,-1])))
                balanced = s.balance(rows,v)
                for weight in s.WEIGHTS:
                    info,z = balanced['all',weight]
                    four.append((*label,weight,*info[:3],*(100*z)))
    subset = [(*k,*info,*(100*v)) for k,(info,v) in s.compare(strata,models).items()]
    return four,ranges,sorted(subset,key=lambda x:tuple(map(str,x)))


def run(root):
    path = root/'effects'
    if path.exists():
        raise FileExistsError(path)
    source = root/'summary'/'checks.json'
    verified = json.loads(source.read_text())
    overlap = json.loads((root/'overlap.json').read_text())['rows']
    data = {}
    reference = None
    for m,seed in product(('reflect','paired','unpaired'),(0,1)):
        f = root/f'{m}_{seed}'/'instances.csv.gz'
        if verified['inputs'][str(f)]!=s.digest(f):
            raise ValueError('Unverified candidate archive')
        r = records(f,overlap)
        index = support(r)
        if reference is None:
            reference = index
        if reference!=index:
            raise ValueError('Source populations differ')
        data[m,seed] = r
    four,ranges,subset = measurements(data)
    original = {(r['method'],r['seed'],r['class'],r['gate'],r['weight']):float(r['joint'])
                for r in s.read(root/'summary'/'pair_2s.csv')}
    if any(abs(original[tuple(map(str,row[:5]))]-row[-1])>1.e-7 for row in four):
        raise ValueError('Recomputed differences do not match original summary')
    path.mkdir(parents=True)
    label = ('method','seed','class','gate')
    s.write(path/'joint_parts.csv',(*label,'weight','scenes','tracks','observations','entry_occupied_pp',
        'entry_wrong_class_pp','old_same_class_pp','old_other_class_pp','delta_joint_pp'),four)
    s.write(path/'drop_one.csv',(*label,'tracks','wins','losses','ties','delta_mean_pp',
        'delta_median_pp','drop_one_min_pp','drop_one_max_pp'),ranges)
    s.write(path/'coverage.csv',('method','seed','class','area','weight','scenes','tracks','observations',
            'voxels','hit','nonfree'),subset)
    report = dict(source=s.digest(source),script=s.digest(Path(__file__)),cross_checked=len(four),
                  outputs={p.name:s.digest(p) for p in sorted(path.iterdir())})
    (path/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('verified',len(four),'joint changes')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v169'))
    run(cli.parse_args().root)
