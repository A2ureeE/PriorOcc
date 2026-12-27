"""Independent count replay, source/support decomposition and per-log sign checks for v217."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v217 as runner

require, digest = runner.require,runner.reg.digest
METRICS = ('mIoU','dynamic8','car','ped','road','ground','manmade','geo')
CONTRASTS = (('drop','native'),('rotate','native'),('reverse','native'),('flat','native'),
             ('wrong','ground'),('drop','ground'),('drop','other'),('drop','gap'),('drop','covered'),
             ('native','top2'),('native','two'),('native','energy'),('native','semantic'),
             ('top2','two'),('two','energy'),('energy','semantic'),('anti','semantic'),
             ('shift','semantic'),('row','semantic'))


def metrics(cm):
    a = np.asarray(cm,dtype=np.float64)
    require(a.shape[-2:] == (18,18) and (a >= 0).all(), 'Bad confusion counts')
    tp = np.diagonal(a,axis1=-2,axis2=-1)
    iou = tp*100./np.maximum(1,a.sum(-1)+a.sum(-2)-tp)
    geo = a[...,:17,:17].sum((-1,-2))*100./np.maximum(1,a.sum((-1,-2))-a[...,17,17])
    dyn = iou[..., [2,3,4,5,6,7,9,10]].mean(-1)
    return np.stack([iou[...,:17].mean(-1),dyn,iou[...,4],iou[...,7],iou[...,11],
                     iou[...,11:15].mean(-1),iou[...,15],geo],-1)


def effects(scores,first,second):
    """Average over the two orders in which disjoint contributions can be added."""
    a,b,c,d = scores['drop'],scores[first],scores[second],scores['native']
    x = .5*(b-a+d-c)
    y = .5*(c-a+d-b)
    require(np.allclose(x+y,d-a,atol=1.e-10),'Lost joint effect')
    return x,y,d-b-c+a


def series(full,hidden):
    require(full.shape[-3:] == (5,18,18) and hidden.shape[-3:] == (4,18,18) and
            (hidden<=full[...,1:,:,:]).all(),'Inconsistent visibility masks')
    a,b = metrics(full),metrics(hidden)
    return dict(now=a[...,0,:],future=a[...,1:,:].mean(-2),two=a[...,4,:],
                hidden=b.mean(-2),hidden_two=b[...,3,:])


def replay(folder):
    report = json.loads((folder/'summary.json').read_text())
    require(not report['features_only'] and report['counts'] == digest(folder/'counts.npz') and
            report['scores'] == digest(folder/'scores.csv') and
            report['sha256']['features.csv'] == digest(folder/'features.csv'), 'Unsealed comparison')
    with np.load(folder/'counts.npz',allow_pickle=False) as data:
        current,hidden,scenes,modes,tokens = (data[k] for k in ('counts','unseen','scenes','modes','tokens'))
    n = report['frames']
    require(len(set(tokens))==n and len(set(scenes))==6 and list(modes)==report['modes'] and
            current.shape==(n,len(modes),5,18,18) and hidden.shape==(n,len(modes),4,18,18),
            'Unexpected anchor/mode shape')
    for values in (current,hidden):
        require((values >= 0).all() and np.all(values.sum(-1)==values[:,:1].sum(-1)),
                'Changed prediction-independent test masks')
    logs = np.array([report['identity']['fold'][s] for s in scenes])
    splits = {'total':np.ones(len(scenes),bool)}
    splits.update({str(s):scenes==s for s in sorted(set(scenes))})
    splits.update({'log'+str(k):logs==k for k in sorted(set(logs))})
    scores = {}
    for key,group in splits.items():
        per = series(current[group].sum(0),hidden[group].sum(0))
        scores[key] = {name:dict(zip(modes,value)) for name,value in per.items()}
    checks = 0
    with (folder/'scores.csv').open() as f:
        for row in csv.DictReader(f):
            stats = scores[row['split']]
            name = row['mode']
            horizons = (('now','now'),('avg','future'),('2s','two')) if row['subset']=='all' else (
                ('avg','hidden'),('2s','hidden_two'))
            for saved,key in horizons:
                for j,metric in enumerate(METRICS):
                    if metric not in ('ground','manmade'):
                        require(abs(stats[key][name][j]-float(row[metric+'_'+saved])) < 1.e-7,
                                'Saved metric mismatch')
                        checks += 1
    require(checks==7*len(modes)*5*6, 'Incomplete score replay')
    return scores,checks,report


def save(folder,out):
    require(not out.exists(),'Use a new output folder')
    scores,checks,report = replay(folder)
    effects_rows,paired = [],[]
    for horizon, values in scores['total'].items():
        for left,right in CONTRASTS:
            if left not in values or right not in values:
                continue
            by_key = {k:stats[horizon][right]-stats[horizon][left] for k,stats in scores.items()}
            scenes = np.stack([d for k,d in by_key.items() if k.startswith('scene-')])
            logs = np.stack([d for k,d in by_key.items() if k.startswith('log')])
            for i,metric in enumerate(METRICS):
                paired.append(dict(horizon=horizon,baseline=left,mode=right,metric=metric,
                                   before=values[left][i],after=values[right][i],delta=by_key['total'][i],
                                   positive_scenes=int((scenes[:,i]>0).sum()),scenes=len(scenes),
                                   positive_logs=int((logs[:,i]>0).sum()),logs=len(logs),
                                   min_log=logs[:,i].min(),max_log=logs[:,i].max()))
        for first,second in [('gap','covered'),('ground','other')]:
            if not set((first,second,'drop','native')).issubset(values):
                continue
            u,v,interaction = effects(values,first,second)
            for i,metric in enumerate(METRICS):
                effects_rows.append(dict(horizon=horizon,metric=metric,first=first,second=second,
                                         first_delta=u[i],second_delta=v[i],joint_delta=u[i]+v[i],
                                         interaction=interaction[i]))
    out.mkdir(parents=True)
    if effects_rows:
        runner.save(out/'effects.csv',effects_rows)
    runner.save(out/'paired.csv',paired)
    summary = dict(checks=checks,frames=report['frames'],clock=report['clock'],device=report['device'],
                   source=digest(folder/'summary.json'),analyzer=digest(Path(__file__)))
    (out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    print(checks,[(v['baseline'],v['mode'],round(v['delta'],5),v['positive_logs'])
                  for v in paired if v['metric']=='mIoU' and v['horizon']=='now'])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    save(args.source,args.out)
