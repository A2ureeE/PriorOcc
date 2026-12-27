"""Do per-column motion estimates predict actual next-step displacement?

Aggregate once per frame and track, then average tracks, not positions.
The past pose is already accounted for in the prediction. No repeated
pose registration is needed for true box translation in the anchor frame.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import predict_v266 as predict, sites_v266 as sites, audit_v211 as report
require,digest = sites.require,sites.digest
ROOT = Path('experiment_reports/v266_error')
KEYS = ('epe','gain','gain_reverse','travel','predicted','bias','active','closer','wrong','near','forward')


def gathered(packet,locations):
    cell = locations//16
    x,y = cell//200,cell%200
    shape = packet['base'][x,y]
    z = np.zeros_like(shape)
    return np.concatenate((z[None],shape[None],packet['flow'][:,x//2,y//2]),0)


def metrics(flow,target,seconds):
    if len(target)!=2 or flow.ndim!=3 or not flow.shape[1] or seconds<=0.:
        raise ValueError('Expected velocity at each visible point for every model')
    pred = flow.astype(np.float64)*seconds
    d = np.asarray(target,dtype=np.float64)
    length = np.linalg.norm(d)
    error = np.linalg.norm(pred-d,axis=2)
    mag = np.linalg.norm(pred,axis=2)
    inv = np.linalg.norm(pred+d,axis=2)
    burn = np.linalg.norm(pred.mean(1)-d,axis=1)
    return np.stack([error.mean(1),length-error.mean(1),length-inv.mean(1),
                     np.full(len(pred),length),mag.mean(1),burn,(mag>1.e-6).mean(1),
                     (error<length-1.e-6).mean(1),(error>length+1.e-6).mean(1),
                     (error<=.8).mean(1),((pred@d)>0.).mean(1)],1)


def aggregate(entries,mode):
    tracks = defaultdict(list)
    for item,values in entries:
        tracks[(item['scene'],item['track'])].append(values)
    scenes = defaultdict(list)
    for (scene,_),values in tracks.items():
        scenes[scene].append(np.mean(values,0))
    if mode=='track':
        return np.mean([np.mean(v,0) for v in tracks.values()],0)
    if mode=='scene':
        return np.mean([np.mean(v,0) for v in scenes.values()],0)
    raise ValueError('Unexpected reduction')


def tables(raw,names):
    rows = []
    for (step,c,kind),entries in sorted(raw.items()):
        count = len(set(obj['track'] for obj,_ in entries))
        all_scenes = sorted(set(obj['scene'] for obj,_ in entries))
        for split in ['track','scene',*all_scenes]:
            filtered = entries if split in ('track','scene') else [
                x for x in entries if x[0]['scene']==split]
            av = aggregate(filtered,'scene' if split=='scene' else 'track')
            require(abs(av[0,1])<1.e-8 and np.allclose(av[:,3],av[0,3]),'Mismatched distances')
            require((av[:,:3]<1.e7).all() and np.isfinite(av).all(),'Nonfinite metrics')
            for name,row in zip(names,av):
                n = len(set(x['track'] for x,_ in filtered))
                rows.append(dict(step=step,cls=c,kind=kind,scope=split,model=name,windows=len(filtered),
                                 tracks=n,**dict(zip(KEYS,row))))
    return rows


def main(args):
    root = args.out/args.name
    require(not root.exists(),'Use new directory')
    meta = predict.read(args.name,args.flow)
    entries,cols = sites.read(args.name)
    raw = defaultdict(list)
    names = ['still','shape',*meta['arms']]
    work = []
    for j,batch in sorted(entries.items()):
        packet = predict.load(args.name,meta,j,args.work)
        for item in batch:
            gt = np.array([item['dx'],item['dy']])
            ids = sites.section(item,'source',cols)
            v = gathered(packet,ids)
            value = metrics(v,gt,.5*item['step'])
            raw[(item['step'],item['cls'],item['kind'])].append((item,value))
            work.append(value)
    data = tables(raw,names)
    root.mkdir(parents=True)
    report.write(root/'results.csv',data)
    np.savez_compressed(root/'raw.npz',metrics=np.stack(work),keys=np.array(KEYS),arms=np.array(names))
    sources = [Path(__file__),args.flow/(args.name+'.json'),sites.OUT]
    summary = dict(inputs={str(p):digest(p) for p in sources},outputs={p.name:digest(p) for p in root.iterdir()},
                   tracks=len(set(row['track'] for v in entries.values() for row in v)),rows=len(work))
    (root/'record.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for row in data:
        if row['scope']=='track' and row['step']==1 and row['kind']=='moving':
            print(row['cls'],row['model'],*[round(row[k],4) for k in ('travel','gain','predicted','active')])


if __name__=='__main__':
    q = ArgumentParser()
    q.add_argument('--name',choices=['train','test'],default='train')
    q.add_argument('--out',type=Path,default=ROOT)
    q.add_argument('--flow',type=Path,default=predict.OUT)
    q.add_argument('--work',type=Path,default=predict.WORK)
    main(q.parse_args())
