"""Re-score both tasks from per-frame counts, refusing mismatched evaluation data."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.forecast_priorocc_mini import bench, metrics


SMALL = dict(bicycle=2,motorcycle=6,cone=8,sidewalk=13)


def detail(cm):
    """Use the same zero-for-empty-union convention as fixed-17 mIoU."""
    tp = np.diag(cm)
    union = cm.sum(0)+cm.sum(1)-tp
    return {name:100*tp[i]/max(1,union[i]) for name,i in SMALL.items()}


def check_seeds(seeds):
    values = tuple(seeds)
    if len(values)<2 or len(set(values))!=len(values) or min(values)<0:
        raise ValueError('Specify at least two distinct nonnegative seeds')
    return tuple(sorted(values))


def score_folder(root, reference, leave_one_out=False, matrices=None, seeds=(0,1)):
    seeds = check_seeds(seeds)
    records = {}
    with (root/'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            if r['scene'] in ('all','full_3d'):
                k = int(2*float(r['seconds'])) if r['scene']=='all' else -1
                key = int(r['seed']), r['method'], k
                if key in records:
                    raise ValueError('Duplicate summary')
                records[key] = r
    names = {r['model'] for r in records.values()}
    name, = names
    full = [s for s,n in bench.MINI_SIZES.items() for _ in range(n)]
    tr, va = bench.scene_split(full,5)
    ids = set(va)
    for seed in seeds:
        meta = json.loads((root/f'{name}_{seed}.json').read_text())
        if (meta['fold']!=5 or meta['train_scenes']!=sorted({full[i] for i in tr}) or
                meta['seed']!=seed or meta['model']!=name or meta['train_anchors']!=206):
            raise ValueError('Training split mismatch')
        if any(meta['sha256']!=r['checkpoint_sha256'] for key,r in records.items() if key[0]==seed):
            raise ValueError('Base model changed')
    maps = {}
    with gzip.open(root/'counts.csv.gz','rt') as f:
        rows = csv.reader(f)
        if next(rows)[6:] != [f'gt{i}_pred{j}' for i in range(18) for j in range(18)]:
            raise ValueError('Wrong matrix order')
        for row in rows:
            seed, scene, anchor, target, method, step = row[:6]
            a, t, k = int(anchor),int(target),int(step)
            if (a not in ids or t not in ids or t!=a+k or full[a]!=scene or full[t]!=scene
                    or not 0<=k<=4 or k and (a-2 not in ids or full[a-2]!=scene)):
                raise ValueError(f'Invalid sequence {row[:6]}')
            cm = np.array(row[6:],dtype=np.int64).reshape(18,18)
            if cm.min()<0 or not np.array_equal(reference.setdefault(t,cm.sum(1)), cm.sum(1)):
                raise ValueError('Inconsistent visible GT')
            frames = maps.setdefault((int(seed),method,k), {})
            if a in frames:
                raise ValueError('Duplicate prediction')
            frames[a] = cm
    if set(records) != set(maps).union({(s,m,-1) for s,m,k in maps}):
        raise ValueError('Reported and archived methods differ')
    if {s for s,m,k in maps}!=set(seeds):
        raise ValueError('Reported seeds differ from requested seeds')
    methods = sorted({key[1] for key in maps})
    expected = {a for a in va if a-2 in ids and a+4 in ids and full[a-2]==full[a]==full[a+4]}
    if len(expected)!=138:
        raise ValueError('Check temporal eligibility')
    for method in methods:
        for seed in seeds:
            for k in range(5):
                if set(maps[seed,method,k])!=(expected if k else ids):
                    raise ValueError(f'Incomplete protocol {root} {seed} {method} step {k}')
            def score(k, scene, excluded=None):
                subset = ids if k==-1 else expected
                cm = sum(v for i,v in maps[seed,method,max(k,0)].items()
                         if i in subset and scene in ('all',full[i]) and full[i]!=excluded)
                if matrices is not None and k != 0 and scene=='all' and excluded is None:
                    matrices[root.name,method,seed,max(k,0)] = cm
                stats = metrics(cm)
                if scene=='all' and excluded is None:
                    record = records[seed,method,k]
                    assert int(record['anchors'])==len(subset)
                    for key in ('miou17','geo','ped','dynamic8','car','truck','road'):
                        np.testing.assert_allclose(stats[key],float(record[key]),rtol=0,atol=1e-8)
                return {**stats,**detail(cm)}
            groups = [(s,None) for s in ('all',*bench.FULL_VAL_MINI)]
            if leave_one_out:
                groups.extend(('all',s) for s in bench.FULL_VAL_MINI)
            for scene,excluded in groups:
                now = score(-1,scene,excluded)
                seq = [score(k,scene,excluded) for k in range(5)]
                label = scene if excluded is None else 'without/'+excluded
                data = dict(run=root.name, model=name, method=method, seed=seed, scene=label,
                            miou3d=now['miou17'], anchors3d=seq[0]['miou17'],
                            **{f'f{k}':seq[k]['miou17'] for k in range(1,5)})
                for key in ('miou17','geo','dynamic8','ped','car','truck','road',*SMALL):
                    if key != 'miou17':
                        data[key+'_3d'] = now[key]
                    data['miou4d' if key=='miou17' else key+'_4d'] = np.mean([v[key] for v in seq[1:]])
                yield data


def write(path, rows):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(roots,out,leave_one_out=False,seeds=(0,1)):
    seeds = check_seeds(seeds)
    reference = {}
    rows = [r for root in roots for r in score_folder(root,reference,leave_one_out,seeds=seeds)]
    reduced = [r for r in rows if r['scene'].startswith('without/')]
    rows = [r for r in rows if not r['scene'].startswith('without/')]
    pairs = {}
    for r in rows:
        if r['scene']=='all':
            pairs.setdefault((r['run'],r['method']),[]).append(r)
    means = []
    for key, pair in pairs.items():
        if tuple(sorted(r['seed'] for r in pair))!=seeds:
            raise ValueError('Incomplete seed pairing')
        x = {k:v for k,v in pair[0].items() if k in ('run','model','method')}
        for k in list(pair[0])[5:]:
            x[k] = np.mean([r[k] for r in pair])
        means.append(x)
        print(*key,*(round(x[k],3) for k in ('miou3d','miou4d','f4','ped_3d','dynamic8_4d')))
    out.mkdir(parents=True,exist_ok=False)
    write(out/'scene_seed.csv',rows)
    write(out/'paired.csv',means)
    if reduced:
        write(out/'leave_one_out.csv',reduced)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('roots',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seeds',nargs='+',type=int,default=(0,1))
    ap.add_argument('--leave-one-out', action='store_true',
                    help='Re-pool confusion matrices after excluding each development scene in turn')
    args = ap.parse_args()
    run(args.roots,args.out,args.leave_one_out,args.seeds)
