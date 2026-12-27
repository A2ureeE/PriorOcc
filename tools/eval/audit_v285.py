"""Audit trajectories paired by held recording and development scene."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v280 as old

ref,dev,classes,collect,events = old.ref,old.dev,old.classes,old.collect,old.events


def splits(info):
    if len(info['positions'])==242:
        yield from old.splits(info)
    else:
        yield from dev.splits(info)


def read(root):
    stamp = json.loads((root/'record.json').read_text())
    name = stamp['name']
    n,anchors,scenes,saved = {'train':(242,206,6,'v280'),'test':(162,138,4,'v282')}[name]
    if stamp['smoke'] or stamp['frames']!=n:
        raise ValueError('Full replay only')
    for path,sig in stamp['inputs'].items():
        if dev.digest(Path(path))!=sig:
            raise ValueError('Source changed')
    data = {}
    for k,digest in stamp['outputs'].items():
        path = root/(k+'.npz')
        if dev.digest(path)!=digest:
            raise ValueError('Changed counts')
        with np.load(path,allow_pickle=False) as f:
            data[k] = dict(f)
    parts = data['counts']
    arms = list(parts['arms'])
    if (arms!=list(stamp['arms']) or arms!=list(data['events']['arms'])
            or arms!=list(data['accounting']['arms']) or len(set(parts['tokens']))!=n
            or int(parts['anchors'].sum())!=anchors or len(arms)!=len(set(arms))):
        raise ValueError('Incomplete forecast replay')
    cm = parts['cm']
    transitions = data['events']['cm']
    if cm.shape!=(len(arms),2,n,5,18,18) or transitions.shape!=(len(arms),2,scenes,4,18,18,18):
        raise ValueError('Unrecognized shapes')
    with np.load(Path('experiment_reports')/saved/'counts.npz',allow_pickle=False) as f:
        base = f['cm'] if name=='train' else f['cm'][list(f['models']).index('prior')]
        for k in ['positions','tokens','scenes','anchors']+(['folds'] if name=='train' else []):
            np.testing.assert_array_equal(parts[k],f[k])
        for key,alias in [('still','still'),('current','raw')]:
            ctrl = base[list(f['arms']).index(alias)]
            same = cm[arms.index(key)]
            np.testing.assert_array_equal(ctrl.sum(-1),same.sum(-1))
            if np.abs(same.astype(np.int64)-ctrl).sum()/2/ctrl.sum()>=1.e-5:
                raise ValueError('Changed reference')
    for group in [['still','current','mixture'],['align','correct','mixalign','mixboth','late'],
                  ['both','stop','early']]:
        for k in group[1:]:
            np.testing.assert_array_equal(cm[arms.index(k),:,:,0],cm[arms.index(group[0]),:,:,0])
    for field in [cm,transitions]:
        total = field.sum(-1)
        np.testing.assert_array_equal(total,np.broadcast_to(total[0,0],total.shape))
    for j,scene in enumerate(data['events']['scenes']):
        use = parts['scenes']==scene
        if not use.any() or (transitions[0,0,j].sum(1)>cm[0,0,use,1:].sum(0)).any():
            raise ValueError('Event outside mask')
    return parts,data['events'],data['accounting']


def audit(root,out):
    info,transfers,account = read(root)
    rows,details,observed,accounting = [],[],[],[]
    if out.exists():
        raise FileExistsError(out)
    for i,name in enumerate(info['arms']):
        for key,mask in splits(info):
            cm = info['cm'][i][:,mask].astype(np.int64).sum(1)
            row,entries = collect(name,key,cm)
            rows.append(row)
            if key=='all':
                print(name,*[round(row[k],5) for k in ('now','future','h1','two','vru_future','dynamic_future')])
            if key.startswith('except'):
                continue
            details.extend(entries)
            ids = np.isin(transfers['scenes'],np.unique(info['scenes'][mask]))
            packet = transfers['cm'][i][:,ids].mean(0).sum(0)
            observed.extend(events(name,key,packet))
        for branch in range(2):
            v = account['mass'][info['anchors'],:,i,branch].reshape(-1,6)
            if not np.isfinite(v).all() or v[:,5].max()>2.e-6 or v[:,4].min()<-.01:
                raise ValueError('Nonconserving update')
            np.testing.assert_allclose(v[:,0],v[:,1]+v[:,2],rtol=1.e-5,atol=.01)
            np.testing.assert_allclose(v[:,3],v[:,0]+v[:,4],rtol=1.e-5,atol=.01)
            accounting.append(dict(model=name,source=['present','past'][branch],offered=v[:,0].mean(),
                                    accepted=v[:,1].mean(),blocked=v[:,2].mean(),departed=v[:,3].mean(),
                                    outside=v[:,4].mean(),max_error=v[:,5].max()))
    out.mkdir(parents=True)
    for file,collection in [('scores',rows),('classes',details),('events',observed),('accounting',accounting)]:
        dev.a.write(out/(file+'.csv'),collection)
    files = [root/'record.json',Path(__file__)]+[Path(m.__file__) for m in (ref,classes,dev,dev.a,old)]
    meta = dict(inputs={str(p):dev.digest(p) for p in files},
                tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v285'))
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v285_audit'))
    opt = parser.parse_args()
    audit(opt.root,opt.out)
