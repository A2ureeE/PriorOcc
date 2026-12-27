"""Exact order-averaged attribution of the three conditional prior decisions."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import conditional as law
from tools.eval import audit_v348 as a

digest,require = a.audit.digest,a.require


def measurements(counts,horizons):
    c = counts[:,horizons].astype('i8')
    classes = a.audit.ratios(c)[0].mean((0,1))
    correct = np.diagonal(c,axis1=2,axis2=3)
    occupied = c[:,:,:17,:17].sum((2,3))
    geo = 100.*occupied/np.maximum(1,c.sum((2,3))-correct[:,:,17])
    out = dict(miou=classes.mean(),vru=classes[[2,6,7]].mean(),geo=geo.mean())
    for k,name in [(2,'cycle'),(6,'motor'),(7,'pedestrian'),(9,'trailer')]:
        out[name] = classes[k]
        out[name+'_tp'] = correct[:,:,k].sum(1).mean()
        out[name+'_fp'] = (c[:,:,:,k].sum(2)-correct[:,:,k]).sum(1).mean()
        out[name+'_from_empty'] = c[:,:,17,k].sum(1).mean()
    return out


def summarize(arms,split,groups,local):
    partitions = [('all',np.ones(len(groups),dtype=bool))]
    if local:
        partitions += [(str(g),groups==g) for g in np.unique(groups)]
    for group,keep in partitions:
        reduced = {name:cm[:,keep].sum(1,dtype='i8') for name,cm in arms.items()}
        for step,indices in [('current',[0]),('future',[1,2,3,4]),('two',[4])]:
            values = {k:measurements(v,indices) for k,v in reduced.items()}
            for field in values['off']:
                levels = np.array([values[m][field] for m in law.ARMS])
                x,y,z = law.decompose(levels)
                gain = levels[7]-levels[0]
                require(np.isfinite(levels).all() and abs(x+y+z-gain)<1.e-6,'Credit is inconsistent')
                yield dict(split=split,partition=group,horizon=step,metric=field,
                           presence_gain=x,group_gain=y,detail_gain=z,delta=gain,
                           **dict(zip(law.ARMS,levels)))


def main(args):
    require(not args.out.exists(),'New directory only')
    records = []
    manifest = dict(code=digest(Path(__file__)),law=digest(Path(law.__file__)),trials={})
    for split in ('train','test'):
        replicas = []
        for seed,tag in enumerate(args.trials):
            archive,folds,meta,sha = a.read(tag,split,seed)
            manifest['trials'][tag+'/'+split] = sha
            if seed:
                for key in meta:
                    np.testing.assert_array_equal(meta[key],first[key])
            first = meta
            ref,_,_,_ = a.read('v350b' if seed else 'v350',split,seed)
            for name in ('prior_fit','off_fit'):
                np.testing.assert_array_equal(archive[name],ref[name])
            for row in folds.values():
                require(max(row['audit']['max_error'][:2])<.00051 and
                        max(row['audit']['max_error'][2:])<2.e-6,'Inconsistent decomposition')
            replicas.append(archive)
        matrices = {key:np.stack([r[key+'_fit'] for r in replicas]) for key in law.ARMS}
        for v in matrices.values():
            np.testing.assert_array_equal(v.sum(-1),matrices['prior'].sum(-1))
        group = meta['folds' if split=='train' else 'scenes']
        for item in summarize(matrices,split,group,True):
            if item['partition']=='all' and item['metric'] in ('miou','vru','cycle','cycle_fp') and item['horizon']!='two':
                print(split,item['horizon'],item['metric'],*[round(item[k],4) for k in
                      ('presence_gain','group_gain','detail_gain','delta','semantic','prior')])
            records.append(item)
    args.out.mkdir(parents=True)
    path = args.out/'credits.csv'
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest['results'] = digest(path)
    (args.out/'record.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--trials',nargs='+',default=['v354','v354b'])
    p.add_argument('--out',type=Path,default=a.ROOT/'v354_credit')
    main(p.parse_args())
