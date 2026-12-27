"""Recompute overlap, per-label counts and paired entry/departure events."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import flash_v275 as ref

dev,classes = ref.dev,ref.classes
MOBILE = [2,3,4,5,6,7,9,10]


def splits(info):
    groups = info['folds']
    yield 'all',np.ones(len(groups),bool)
    for j in sorted(set(groups)):
        yield 'log'+str(j),groups==j
        yield 'except'+str(j),groups!=j
    for name in sorted(set(info['scenes'])):
        yield str(name),info['scenes']==name


def events(name,key,cm):
    """Current truth, future truth and future prediction in world alignment."""
    for step,now in enumerate([cm.sum(0),*cm]):
        for i in MOBILE:
            other = np.arange(18)!=i
            entry = now[other,i].sum(0)
            remain = now[i,i]
            release = now[i,other]
            truth = now[i]
            hit = np.diag(truth)
            yield dict(model=name,split=key,step=step,cls=classes.CATEGORIES[i],
                       entry=entry.sum(),entered=entry[i],still=remain.sum(),held=remain[i],
                       depart=release.sum(),ghost=release[:,i].sum(),restored=hit[other].sum(),
                       vacancy=truth[17].sum(),free=hit[17],
                       ground=truth[11:15].sum(),surface=hit[11:15].sum())


def collect(name,key,cm):
    row,entries = ref.stats(name,key,cm)
    iou,support,tp,fp = classes.analyze(cm)
    row['dynamic_future'] = iou[1:,MOBILE].mean()
    for k in range(1,5):
        row['h'+str(k)] = iou[k,:17].mean()
        row['mobile'+str(k)] = iou[k,MOBILE].mean()
        for j,item in enumerate(entries):
            item['h'+str(k)] = iou[k,j]
            item['tp'+str(k)] = tp[k,j]
            item['fp'+str(k)] = fp[k,j]
    return row,entries


def read(root):
    stamp = json.loads((root/'record.json').read_text())
    if stamp['smoke'] or stamp['frames']!=242:
        raise ValueError('Full replay only')
    data = {}
    for k,digest in stamp['outputs'].items():
        path = root/(k+'.npz')
        if dev.digest(path)!=digest:
            raise ValueError('Changed counts')
        with np.load(path,allow_pickle=False) as f:
            data[k] = dict(f)
    parts = data['counts']
    arms = list(parts['arms'])
    if (arms!=stamp['arms'] or arms!=list(data['events']['arms']) or arms[1:]!=list(data['accounting']['arms'])
            or len(set(parts['tokens']))!=242 or int(parts['anchors'].sum())!=206
            or len(arms)!=len(set(arms)) or set(parts['folds'])!=set(range(4))):
        raise ValueError('Incomplete forecast replay')
    cm = parts['cm']
    transitions = data['events']['cm']
    if cm.shape!=(len(arms),2,242,5,18,18) or transitions.shape!=(len(arms),2,6,4,18,18,18):
        raise ValueError('Unrecognized shapes')
    np.testing.assert_array_equal(cm[:,:,:,0],np.broadcast_to(cm[:1,:,:,0],cm[:,:,:,0].shape))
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
        if i:
            v = account['mass'][info['anchors'],:,i-1].mean(1)
            if not np.isfinite(v).all() or v[:,5].max()>2.e-6:
                raise ValueError('Nonconserving update')
            np.testing.assert_allclose(v[:,0],v[:,1]+v[:,2],rtol=1.e-5,atol=.01)
            accounting.append(dict(model=name,offered=v[:,0].mean(),accepted=v[:,1].mean(),
                                    blocked=v[:,2].mean(),departed=v[:,3].mean(),outside=v[:,4].mean(),
                                    max_error=v[:,5].max()))
    out.mkdir(parents=True)
    for file,collection in [('scores',rows),('classes',details),('events',observed),('accounting',accounting)]:
        dev.a.write(out/(file+'.csv'),collection)
    files = [root/'record.json',Path(__file__)]+[Path(m.__file__) for m in (ref,classes,dev,dev.a)]
    meta = dict(inputs={str(p):dev.digest(p) for p in files},
                tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v280'))
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v280_audit'))
    opt = parser.parse_args()
    audit(opt.root,opt.out)
