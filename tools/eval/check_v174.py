"""Independent cross-check and paired track deltas from archived v174 counts."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import summarize_v169 as summary


def crosscheck(root,source):
    previous = {}
    for r in summary.read(source/'coverage.csv.gz'):
        if r['weight']=='voxel' or r['group'] not in ('paired','static'):
            continue
        if r['method'] in ('v130_0','v130_1','history','world'):
            key = tuple(r[k] for k in ('method','class','seconds','metric','scope','weight'))
            if key in previous:
                raise ValueError('Duplicate reference group')
            previous[key] = float(r['percent'])
    n = 0
    for r in summary.read(root/'regions.csv.gz'):
        if r['source']!='oracle' or r['method'] not in ('point','history','still') or r['seed']=='avg':
            continue
        label = {'point':'v130_'+r['seed'],'history':'history','still':'world'}[r['method']]
        key = (label,*(r[k] for k in ('class','seconds','metric','scope','weight')))
        if abs(previous[key]-float(r['percent']))>1.e-6:
            raise ValueError('Earlier reach study disagrees with oracle control')
        n += 1
    if 2*n!=3*len(previous) or not n:
        raise ValueError('Incomplete cross-check')
    return n


def ratio(r,method):
    hit = int(r['student_'+method+'_hit'])/(int(r['entered'])+int(r['target']))
    z = int(r['student_'+method+'_stale'])/max(1,int(r['vacated']))
    if not 0<=min(hit,z)<=max(hit,z)<=1:
        raise ValueError('Invalid probability')
    return np.array([hit,z,hit*(1-z)])


def deltas(root):
    fields = ('scene','track','anchor','step','cls','status','target','entered','vacated')
    rows = [list(summary.read(root/f'seed_{s}'/'tracks.csv.gz')) for s in (0,1)]
    if len(rows[0])!=len(rows[1]):
        raise ValueError('Seed count mismatch')
    for a,b in zip(*rows):
        if any(a[k]!=b[k] for k in fields):
            raise ValueError('Not a matched observation')
    for k,c in product(range(1,5),(4,7)):
        grouped = defaultdict(list)
        for a,b in zip(*rows):
            if (int(a['step']),int(a['cls']))!=(k,c):
                continue
            group = 'paired' if int(a['entered']) else 'static'
            methods = ('still','point','pooled','one','no_camera','whole','reverse_whole')
            values = np.stack([.5*(ratio(a,m)+ratio(b,m)) for m in methods])
            grouped[group,a['scene'],a['track']].append(values)
        for status in ('paired','static'):
            data = np.stack([np.mean(v,axis=0) for (g,_,_),v in grouped.items() if g==status])
            for j,name in enumerate(methods):
                if name=='whole':
                    continue
                diff = (data[:,5]-data[:,j])*100
                for field,x in zip(('joint','vacated','entered') if status=='paired' else ('static',),
                                   diff[:,[2,1,0]].T if status=='paired' else diff[:,:1].T):
                    loo = (x.sum()-x)/(len(x)-1)
                    yield (.5*k,c,field,name,len(x),int((x>1.e-9).sum()),int((x< -1.e-9).sum()),
                           int((np.abs(x)<=1.e-9).sum()),x.mean(),np.median(x),loo.min(),loo.max())


def run(root,out):
    if out.exists():
        raise FileExistsError(out)
    source = root.parent/'v169'/'reach'
    manifest = json.loads((root/'checks.json').read_text())
    for p,h in manifest['outputs'].items():
        if summary.digest(root/p)!=h:
            raise ValueError('Archive changed')
    n = crosscheck(root,source)
    rows = list(deltas(root))
    out.mkdir(parents=True)
    path = out/'whole_minus_control.csv'
    summary.write(path,('seconds','class','metric','control','tracks','wins','losses','ties',
                        'mean_pp','median_pp','drop_one_min_pp','drop_one_max_pp'),rows)
    print('check',n,'contrasts',len(rows))
    report = dict(oracle_controls_equal_to_v169=n,rows=len(rows),source=summary.digest(root/'checks.json'),
                  earlier=summary.digest(source/'coverage.csv.gz'),output=summary.digest(path),
                  script=summary.digest(Path(__file__)))
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v174'))
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v174/validation'))
    args = parser.parse_args()
    run(args.root,args.out)
