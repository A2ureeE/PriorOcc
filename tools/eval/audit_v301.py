"""Count each visible nonempty voxel exactly once, including unprojectable cells."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v292 as old


def metrics(key,arm,conf,cost):
    hit = conf[:,:17].diagonal()
    support = conf[:,:17].sum(1)
    target = conf.sum(1)
    fp = conf[:,:17].sum(0)-hit
    all_iou = 100.*hit/(target+fp).clip(min=1)
    iou = 100.*hit/(support+fp).clip(min=1)
    row = dict(model=arm,split=key,n=int(target.sum()),covered=int(support.sum()),accuracy=100.*hit.sum()/target.sum(),
               supported_accuracy=100.*hit.sum()/support.sum(),label_iou=all_iou.mean(),conditional_iou=iou.mean(),
               vru=all_iou[[2,6,7]].mean(),vru_accuracy=100.*hit[[2,6,7]].sum()/target[[2,6,7]].sum().clip(min=1),
               nll=cost.sum()/support.sum(),without_trailer=np.delete(all_iou,9).mean())
    details = [dict(model=arm,split=key,index=i,category=category,n=int(target[i]),covered=int(support[i]),
                    tp=int(hit[i]),fp=int(fp[i]),now=all_iou[i],conditional=iou[i],
                    nll=cost[i]/max(1,support[i]))
               for i,category in enumerate(old.group.classes.CATEGORIES)]
    return row,details


def run(root,out):
    record = json.loads((root/'record.json').read_text())
    if (record['hash']!=old.digest(root/'counts.npz') or
            not all(old.digest(Path(p))==h for p,h in record['inputs'].items())):
        raise ValueError('Data or code changed')
    with np.load(root/'counts.npz',allow_pickle=False) as f:
        data = dict(f)
    arms = list(data['arms'])
    counts = data['cm']
    if (counts.shape!=(len(arms),242,17,18) or len(arms)!=len(set(arms)) or
            (counts<0).any() or not np.isfinite(data['nll']).all() or data['nll'].min()<0.):
        raise ValueError('Incomplete conditional measurements')
    baseline = Path('experiment_reports/v296/mixboth/train')
    if old.digest(baseline/'counts.npz')!=json.loads((baseline/'record.json').read_text())['outputs']['counts']:
        raise ValueError('Changed reference')
    with np.load(baseline/'counts.npz',allow_pickle=False) as f:
        for key in ['positions','tokens','scenes','folds']:
            np.testing.assert_array_equal(data[key],f[key])
        gt = f['cm'][0,0,:,0,:17].sum(-1)
    np.testing.assert_array_equal(counts.sum(-1),np.broadcast_to(gt,counts.shape[:-1]))
    np.testing.assert_array_equal(counts[:,:,:,17],np.broadcast_to(counts[0,:,:,17],counts.shape[:-1]))
    if gt.sum()!=record['seen'] or counts[0,:,:,:17].sum()!=record['support']:
        raise ValueError('Exposure discrepancy')
    summary,details = [],[]
    for key,keep in old.group.splits(data):
        for i,arm in enumerate(arms):
            row,lines = metrics(key,arm,counts[i,keep].sum(0),data['nll'][i,keep].sum(0))
            summary.append(row)
            if not key.startswith('except'):
                details.extend(lines)
            if key=='all':
                print(arm,*(round(row[a],5) for a in ('label_iou','vru','accuracy','nll')))
    out.mkdir(parents=True)
    old.csv.write(out/'scores.csv',summary)
    old.csv.write(out/'classes.csv',details)
    files = [Path(__file__),Path(old.__file__),root/'record.json',baseline/'record.json']
    rec = dict(inputs={str(p):old.digest(p) for p in files},
               tables={p.name:old.digest(p) for p in out.iterdir()})
    (out/'record.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports/v301'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v301_audit'))
    args = p.parse_args()
    run(args.root,args.out)
