"""Independently recompute streaming mIoU, per-class counts and paired latencies."""
import csv
import json
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import flash_v275 as ref

dev,root = ref.dev,ref.root


def check(path,value):
    p = Path(path)
    if p.is_absolute():
        parts = p.parts
        p = Path(*parts[parts.index('tools'):])
    if dev.digest(p)!=value:
        raise ValueError(f'Changed source {p}')


def audit(folder,out,target):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((folder/'summary.json').read_text())
    if meta['smoke'] or meta['frames']!=162 or meta['seed']!=0:
        raise ValueError('Incomplete run')
    for path,h in meta['inputs'].items():
        check(path,h)
    data,idx,_ = dev.a.load(root/'v207')
    denom = data['public'].sum(-1)
    assert denom.sum()==47617421 and idx['anchor'].sum()==138
    with (folder/'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    arms = [x['variant'] for x in meta['timing']]
    if target not in arms or 'clock' not in arms or len(set(arms))!=len(arms) or len(rows)!=162*len(arms):
        raise ValueError('Missing control')
    ms = {k:[] for k in arms}
    cold = []
    for j,scene in enumerate(idx['scenes']):
        block = [r for r in rows if int(r['frame'])==j]
        cold.append(j==0 or scene!=idx['scenes'][j-1])
        if sorted(r['name'] for r in block)!=sorted(arms) or sorted(int(r['slot']) for r in block)!=list(range(len(arms))):
            raise ValueError('Missing or duplicated timing')
        for r in block:
            if r['scene']!=scene or r['cold']!=str(cold[-1]):
                raise ValueError('Misaligned scene')
            ms[r['name']].append(float(r['ms']))
    keep = ~np.array(cold)
    assert keep.sum()==158
    scores,classes,timings,pairs,src = [],[],[],[],{}
    for row in meta['timing']:
        arm = row['variant']
        table,frames,info = dev.a.load(folder/arm)
        if (info['smoke'] or set(frames)!=set(idx) or any(not np.array_equal(frames[k],v) for k,v in idx.items())
                or info['timing']!=row or info['memory']!=meta['memory'][arm] or info['replay']['fraction']>=.003):
            raise ValueError('Changed frame selection or failed implementation check')
        per_seed = ref.verify(table,info,'fitted',denom)
        src[arm] = dict(counts=info['counts'],results=dev.digest(folder/arm/'results.json'))
        raw = np.asarray(ms[arm])
        for name,x in [('all',raw),('steady',raw[keep])]:
            r = row[name]
            result = [x.mean(),np.median(x),np.quantile(x,.90),1000./x.mean()]
            np.testing.assert_allclose(result,[r[k] for k in ('mean','median','p90','per_second')],rtol=1.e-10)
            timings.append(dict(model=arm,scope=name,frames=len(x),mean=result[0],median=result[1],p90=result[2],
                                fps=result[3],peak_mib=info['memory']['peak_mib']))
        for split,mask in dev.splits(idx):
            score,by_class = ref.stats(arm,split,per_seed[:,mask].sum(1,dtype=np.int64))
            scores.append(score)
            classes.extend(by_class)
            diff = (np.asarray(ms[target])-raw)[mask&keep]
            pairs.append(dict(candidate=target,reference=arm,split=split,frames=len(diff),mean=diff.mean(),
                              median=np.median(diff),faster=int((diff<0.).sum())))
            if split=='all':
                print(arm,*[round(float(score[k]),5) for k in ('now','future','two','vru_now','vru_future')],
                      round(diff.mean(),4),flush=True)
    out.mkdir(parents=True)
    for k,table in [('scores',scores),('classes',classes),('timings',timings),('paired',pairs)]:
        dev.a.write(out/(k+'.csv'),table)
    files = [Path(__file__),folder/'summary.json',*(Path(m.__file__) for m in (dev,ref,ref.classes,dev.a))]
    checks = dict(source=src,programs={str(p):dev.digest(p) for p in files},
                  tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--target',required=True)
    args = p.parse_args()
    audit(args.folder,args.out,args.target)
