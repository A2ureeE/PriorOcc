"""Reconstruct the field-of-view x channel-order trial from per-frame counts.

Use scene subsets and deleted-class sensitivity, not i.i.d. frame p-values.
Cross-check every reported comparison against the original per-run counts.
"""
import csv
import gzip
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ARMS = ('reflect','swapped','bottom_rgb','bottom_bgr','center_bgr','cubic_bgr')
TARGETS = ('now','half','one','one_half','two','future')
EFFECTS = dict(
    channel_full=(-1,1,0,0,0,0),channel_bottom=(0,0,-1,1,0,0),
    crop_rgb=(-1,0,1,0,0,0),crop_bgr=(0,-1,0,1,0,0),
    channel_mean=(-.5,.5,-.5,.5,0,0),crop_mean=(-.5,-.5,.5,.5,0,0),
    interaction=(1,-1,-1,1,0,0),center_vs_bottom=(0,0,0,-1,1,0),
    cubic_vs_linear=(0,0,0,-1,0,1))
for j,name in enumerate(ARMS[1:],1):
    EFFECTS['gain_'+name] = tuple(int(i==j)-int(i==0) for i in range(len(ARMS)))


def read_counts(file):
    rows = {}
    with gzip.open(file,'rt') as stream:
        rd = csv.reader(stream)
        header = next(rd)
        if header!=['seed','scene','anchor','target','method','step']+[
                f'gt{i}_pred{j}' for i in range(18) for j in range(18)]:
            raise ValueError('Unknown count format')
        for seed,scene,a,t,mode,k,*values in rd:
            key = int(seed),scene,int(a),int(t),int(k)
            if key in rows or mode!='fixed_flux' or key[0] not in (0,1) or int(t)-int(a)!=int(k):
                raise ValueError('Invalid frame pairing')
            counts = np.array(values,dtype=np.int64).reshape(18,18)
            if (counts<0).any() or counts.sum()<=0:
                raise ValueError('Invalid count')
            rows[key] = counts
    if len(rows)!=2*(162+4*138):
        raise ValueError('Not all development observations were reported')
    return rows


def collect(root):
    inputs = [root/('v150' if name=='reflect' else 'v196')/name/'counts.csv.gz' for name in ARMS]
    sources = [read_counts(file) for file in inputs]
    scenes = sorted({key[1] for key in sources[0]})
    if len(scenes)!=4:
        raise ValueError('Wrong scene list')
    cm = np.zeros((6,2,4,5,18,18),np.int64)
    for key,original in sources[0].items():
        s,scene,a,t,k = key
        counts = np.stack([bank[key] for bank in sources])
        if not (counts.sum(-1)==original.sum(-1)).all():
            raise ValueError('Truth support differs between methods')
        cm[:,s,scenes.index(scene),k] += counts
    if not (cm[:,0].sum(-1)==cm[:,1].sum(-1)).all():
        raise ValueError('Truth support differs between seeds')
    return cm,scenes,{arm:sha256(f.read_bytes()).hexdigest() for arm,f in zip(ARMS,inputs)}


def scores(cm):
    diag = np.diagonal(cm,axis1=-2,axis2=-1)
    union = cm.sum(-1)+cm.sum(-2)-diag
    iou = (100.*diag/np.maximum(union,1))[...,:17]
    return np.concatenate([iou,iou[...,1:,:].mean(-2,keepdims=True)],axis=-2)


def main(base,out):
    cm,scenes,files = collect(base)
    keys = [(s,[i]) for i,s in enumerate(scenes)]+[
        ('drop_'+s,[j for j in range(4) if j!=i]) for i,s in enumerate(scenes)]+[('all',list(range(4)))]
    output = []
    effect = np.array(list(EFFECTS.values()),dtype=np.float64)
    if effect.sum(1).any():
        raise ValueError('Invalid contrast')
    details = []
    for name,ids in keys:
        per_class = scores(cm[:,:,ids].sum(2))
        deltas = np.einsum('ea,astc->estc',effect,per_class)
        for k,label in enumerate(EFFECTS):
            for seed in range(3):
                x = deltas[k,seed] if seed!=2 else deltas[k].mean(0)
                change = x.mean(-1)
                drop = (x.sum(-1,keepdims=True)-x)/16.
                row = dict(contrast=label,scenes=name,seed=seed if seed<2 else 'both',
                           **dict(zip(TARGETS,change)))
                for pos,t in [(0,'now'),(4,'two'),(5,'future')]:
                    row[t+'_min_without_class'] = float(drop[pos].min())
                    row[t+'_most_influential'] = int(drop[pos].argmin())
                    row[t+'_positive'] = int((x[pos]>0).sum())
                output.append(row)
                if name=='all':
                    details.extend(dict(contrast=label,seed=row['seed'],category=c,
                                        **dict(zip(TARGETS,x[:,c]))) for c in range(17))
        if name=='all':
            summary = {r['run']:r for r in csv.DictReader((base/'v196/summary/paired.csv').open())}
            for arm,y in zip(ARMS,per_class.mean((1,3))):
                np.testing.assert_allclose(y,[float(summary[arm][k]) for k in
                    ('miou3d','f1','f2','f3','f4','miou4d')],rtol=0,atol=1.e-10)
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('contrast',output),('classes',details)]:
        with (out/(filename+'.csv')).open('x') as f:
            writer = csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    report = dict(scenes=scenes,arms=ARMS,contrasts=EFFECTS,files=files,rows=len(output),classes=len(details),
                  observations=6*2*(162+4*138),script=sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for r in output:
        if r['scenes']=='all' and r['seed']=='both':
            print(r['contrast'],*[round(r[k],5) for k in ('now','future','two','now_min_without_class')])


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--base',type=Path,default=Path('experiment_reports'))
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v196_factor'))
    args = cli.parse_args()
    main(args.base,args.out)
