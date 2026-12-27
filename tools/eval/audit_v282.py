"""Audit replays against M1 and the unmodified 3D prior on the same development set."""
from pathlib import Path
import json
from argparse import ArgumentParser
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v280 as audit
dev = audit.dev


def read(root):
    stamp = json.loads((root/'record.json').read_text())
    if stamp['smoke'] or stamp['positions']!=162:
        raise ValueError('Insufficient replay')
    data = {}
    for file,sig in stamp['source'].items():
        if dev.digest(Path(file))!=sig:
            raise ValueError('Source changed')
    for name,sig in stamp['outputs'].items():
        path = root/(name+'.npz')
        if dev.digest(path)!=sig:
            raise ValueError('Unrecorded replay')
        with np.load(path,allow_pickle=False) as pack:
            data[name] = dict(pack)
        if list(data[name]['models'])!=list(stamp['models']):
            raise ValueError('Changed model order')
    info,e = data['counts'],data['events']
    if (list(info['arms'])!=stamp['arms'] or list(e['arms'])!=stamp['arms']
            or list(data['accounting']['arms'])!=stamp['arms'][1:]):
        raise ValueError('Duplicated or missing motion arm')
    if info['cm'].shape!=(2,len(info['arms']),2,162,5,18,18) or e['cm'].shape!=(2,len(info['arms']),2,4,4,18,18,18):
        raise ValueError('Unexpected shapes')
    for k,folder in enumerate(stamp['models'].values()):
        legacy,ids,_ = dev.a.load(Path('experiment_reports')/folder)
        np.testing.assert_array_equal(info['anchors'],ids['anchor'])
        for label in ('scenes','tokens','positions'):
            np.testing.assert_array_equal(info[label],ids[label])
        for s in (0,1):
            old = legacy['fitted'+str(s)].astype(np.int64)
            truth = old.sum(-1)
            cm = info['cm'][k,:,s]
            np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(truth,cm.shape[:-1]))
            np.testing.assert_array_equal(cm[:,:,0],np.broadcast_to(cm[0,:,0],cm[:,:,0].shape))
            if old.sum()!=47617421 or np.abs(old-cm[0]).sum()/2/old.sum()>=.0001:
                raise ValueError('Different replay')
    counts = e['cm'].sum(-1)
    np.testing.assert_array_equal(counts,np.broadcast_to(counts[0,0,0],counts.shape))
    for i,scene in enumerate(e['scenes']):
        sel = info['scenes']==scene
        if not sel.any() or (e['cm'][0,0,0,i].sum(1)>info['cm'][0,0,0,sel,1:].sum(0)).any():
            raise ValueError('Outside camera mask')
    return data,ids


def score(root,out):
    data,index = read(root)
    info,e,stat = data['counts'],data['events'],data['accounting']
    results,details,observed,budget = [],[],[],[]
    for i,m in enumerate(info['models']):
        for j,a in enumerate(info['arms']):
            name = m+'-'+a
            for key,mask in dev.splits(index):
                cm = info['cm'][i,j][:,mask].astype(np.int64).sum(1)
                row,entries = audit.collect(name,key,cm)
                results.append(row)
                if key=='all':
                    print(name,*[round(row[k],5) for k in ('now','future','h1','two','vru_future','dynamic_future')])
                if key.startswith('except'):
                    continue
                details.extend(entries)
                take = np.isin(e['scenes'],np.unique(info['scenes'][mask]))
                summary = e['cm'][i,j][:,take].mean(0).sum(0)
                observed.extend(audit.events(name,key,summary))
            if j:
                records = stat['mass'][i][info['anchors'],:,j-1].mean(1)
                if records[:,5].max()>2.e-6 or not np.isfinite(records).all():
                    raise ValueError('Unnormalized moved posterior')
                np.testing.assert_allclose(records[:,0],records[:,1]+records[:,2],rtol=1.e-5,atol=.01)
                budget.append(dict(model=name,offered=records[:,0].mean(),accepted=records[:,1].mean(),
                                   blocked=records[:,2].mean(),departed=records[:,3].mean(),outside=records[:,4].mean(),
                                   max_error=records[:,5].max()))
    out.mkdir(parents=True)
    for name,rows in [('scores',results),('classes',details),('events',observed),('accounting',budget)]:
        dev.a.write(out/(name+'.csv'),rows)
    files = [root/'record.json',Path(__file__)]+[Path(m.__file__) for m in (audit,audit.ref,audit.classes,dev,dev.a)]
    meta = dict(inputs={str(p):dev.digest(p) for p in files},tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v282'))
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v282_audit'))
    args = parser.parse_args()
    score(args.root,args.out)
