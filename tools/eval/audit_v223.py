"""Verify all v213/v223/v226 counts, masks, seeds, and aggregate conventions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v211 as a


def stats(c):
    record = a.calculate(c)
    hit = c.diagonal(axis1=-2,axis2=-1)
    unions = c.sum(-1)+c.sum(-2)-hit
    cls = 100.*hit[:,:17]/unions[:,:17].clip(min=1)
    for k in range(1,5):
        record['step'+str(k)] = cls[k].mean()
    for k in range(17):
        record['now_c'+str(k)],record['future_c'+str(k)] = cls[0,k],cls[1:,k].mean()
    return record


def splits(index):
    scenes = index['scenes']
    yield 'all',np.ones(len(scenes),bool)
    for name in dict.fromkeys(scenes.tolist()):
        yield name,scenes==name
        yield 'except_'+name,scenes!=name


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def label(path,name):
    if path.name=='v211_temporal':
        return 'reference'
    if path.name.startswith('fix_'):
        return path.parent.name+'/'+path.name
    return path.name


def inspect(paths,ref,index,denom):
    manifest,rows = {},[]
    for path in paths:
        tables,ids,info = a.load(path)
        if set(ids)!=set(index) or any(not np.array_equal(index[k],ids[k]) for k in index):
            raise ValueError('Wrong frame order or identities')
        tag = label(path,None)
        if tag in manifest:
            raise ValueError('Non-unique label')
        manifest[tag] = dict(folder=str(path),source=digest(path/'results.json'),
                             modes=len(tables),count=info['counts'])
        if path.name.startswith('fix_') and info['base']!=digest(path.parent/'results.json'):
            raise ValueError('Reference weights do not match')
        if path.name!='v211_temporal' and 'checkpoint' in info and info['checkpoint']!=digest(ref/'results.json'):
            raise ValueError('Wrong external baseline')
        for name,c in tables.items():
            np.testing.assert_array_equal(c.sum(-1),denom)
            meta = info['results' if path==ref else 'metrics'][name]
            meta = {k.removeprefix('static_'):v for k,v in meta.items()}
            for split,mask in splits(index):
                record = stats(c[mask].sum(0))
                if split=='all':
                    np.testing.assert_allclose([record['now'],record['future'],record['two']],
                                               [meta['now'],meta['future_mean'],meta['two_seconds']],
                                               rtol=0,atol=1.e-9)
                rows.append(dict(method=tag,mode=name,split=split,**record))
    return manifest,rows


def paired(rows):
    index = {(r['method'],r['mode'],r['split']):r for r in rows}
    for r in rows:
        name = r['mode']
        if name.endswith('1'):
            continue
        seed = name.endswith('0')
        mate = index[r['method'],name[:-1]+'1',r['split']] if seed else r
        z = {k:(r[k]+mate[k])*.5 for k in r if k not in ('mode','method','split')}
        yield dict(method=r['method'],mode=name[:-1] if seed else name,split=r['split'],**z)


def main(root,out,ref):
    if out.exists():
        raise FileExistsError(out)
    old,index,_ = a.load(ref)
    denom = old['static'].sum(-1)
    folders = sorted(p.parent for p in root.rglob('counts.npz'))
    if not folders:
        raise ValueError('Missing count archives')
    manifest,rows = inspect([ref]+folders,ref,index,denom)
    out.mkdir(parents=True)
    averages = list(paired(rows))
    a.write(out/'seeds.csv',rows)
    a.write(out/'paired.csv',averages)
    checks = dict(program=digest(Path(__file__)),formula=digest(Path(a.__file__)),inputs=manifest,
                  paired=digest(out/'paired.csv'),seeds=digest(out/'seeds.csv'),
                  confusion_matrices=sum(r['modes'] for r in manifest.values())*714,
                  visible=int(denom.sum()))
    (out/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    for r in averages:
        if r['split']=='all' and (len(folders)==1 or r['mode']=='fitted'):
            print(r['method'],r['mode'],*[round(r[k],4) for k in
                                          ('now','future','two','geo_now','dynamic_now','car_now','ped_now')])


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--ref',type=Path,default=Path('experiment_reports/v211_temporal'))
    x = p.parse_args()
    main(x.root,x.out,x.ref)
