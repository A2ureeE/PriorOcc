"""Independent checks on current/future transitions and learned transport."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v287 as scores

base = scores.a
digest = scores.dev.digest


def transitions(root,name,out):
    data = scores.read(root,name)
    packet = data['events']
    counts = data['counts']
    arms = list(counts['arms'])
    labels = sorted(set(counts['scenes']))
    expected = Path('experiment_reports')/('v285' if name=='train' else 'v285dev')
    if (packet['cm'].shape!=(len(arms),2,len(labels),4,18,18,18) or (packet['cm']<0).any()
            or list(packet['arms'])!=arms or list(packet['scenes'])!=labels):
        raise ValueError('Bad event table')
    if digest(expected/'events.npz')!=json.loads((expected/'record.json').read_text())['outputs']['events']:
        raise ValueError('Changed v28.5 events')
    x = packet['cm']
    with np.load(expected/'events.npz',allow_pickle=False) as f:
        ref = f['cm'][list(f['arms']).index('mixboth')]
        ref = ref[:,[list(f['scenes']).index(k) for k in labels]].astype('i8')
    np.testing.assert_array_equal(x.sum(-1),np.broadcast_to(ref.sum(-1),x.shape[:-1]))
    for k,scene in enumerate(labels):
        total = counts['cm'][:,:,counts['scenes']==scene,1:].sum(2)
        if (x[:,:,k].sum(3)>total).any():
            raise ValueError('Common visibility larger than official visible support')
    difference = np.abs(x[0]-ref).sum()//2
    if difference>ref.sum()*.00001:
        raise ValueError('Cannot recover the causal baseline')
    stat = packet['activity']
    if stat.shape!=(len(arms),2,len(counts['tokens']),2,2) or not np.isfinite(stat).all():
        raise ValueError('Bad movement diagnostics')
    if (stat<0).any() or (stat[:,:,:,:,1]>stat[:,:,:,:,0]).any():
        raise ValueError('Invalid moved fraction')
    items,activity = [],[]
    for i,arm in enumerate(arms):
        for key,keep in (base.splits(counts) if name=='train' else scores.dev.splits(counts)):
            if key.startswith('except'):
                continue
            use = np.isin(labels,np.unique(counts['scenes'][keep]))
            cm = x[i][:,use].mean(0).sum(0)
            items.extend(base.events(arm,key,cm))
            total,mass = stat[i][:,keep].sum((0,1,2))
            activity.append(dict(model=arm,split=key,columns=int(total/2),moved=mass/2,rate=mass/max(1,total)))
    out.mkdir(parents=True)
    scores.dev.a.write(out/'events.csv',items)
    scores.dev.a.write(out/'activity.csv',activity)
    inputs = [Path(__file__),Path(base.__file__),Path(scores.__file__),expected/'record.json',root/'record.json']
    meta = dict(inputs={str(p):digest(p) for p in inputs},difference=int(difference),common=int(ref[0].sum()),
                outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'record.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(name,meta['difference'],meta['common'],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    for group in ('train','test'):
        transitions(args.root/group,group,args.out/group)
