"""Cross-fit a training-only ground readout on v211 camera features, one held-out log at a time."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import archive_v211 as cache, space_v211 as space, geometry_v212 as geom
from tools.eval import measure_metric_v199 as exact

reg, require = geom.reg, geom.require
PENALTY = .01
OUTPUT = Path('experiment_reports/v217_prior')


def load_training(root):
    reg.windows.worker_init(0)
    ds, raw = exact.train(root)
    report = json.loads(cache.REPORT.read_text())
    table, fpn = cache.load('train')
    keys = [r['token'] for r in ds.infos]
    require(tuple(keys) == tuple(table['tokens']) and len(ds.indices) == cache.table.SAMPLES['train']
            and len(set(ds.scenes)) == 6 and ds.training, 'Wrong anchor order or split')
    scenes = reg.by_id(raw.meta/'scene.json')
    logs = {row['scene_name']: scenes[row['scene_token']]['log_token'] for row in ds.infos}
    labels = {key:i for i,key in enumerate(sorted(set(logs.values())))}
    folds = {scene:labels[log] for scene,log in logs.items()}
    require(len(labels) >= 2, 'Need separate recordings')
    info = dict(train=ds.identity, fold=folds, origin=report['checkpoint'],
                fpn=report['sha']['train'], root=str(cache.ROOT),
                tables=reg.digest(cache.ROOT/'train_geometry.npz'),
                archive=reg.digest(cache.REPORT), source=reg.digest(Path(__file__)))
    return ds,table,fpn,info


def solve(groups, holdout):
    """Only other logs enter the design or label moments. No normalization over the test log."""
    other = [i for i in groups if i != holdout]
    require(holdout in groups and len(other) > 0, 'Invalid split')
    gram,rhs,seen,good = [sum(groups[i][j] for i in other) for j in range(4)]
    n = gram[-1,-1]
    require(n > 1 and good.sum() <= n, 'Missing supervision')
    mean = gram[:-1,-1]/n
    base = rhs[-1]/n
    covariance = gram[:-1,:-1]/n-np.outer(mean,mean)
    slope = rhs[:-1]/n-mean*base
    ridge = np.trace(covariance)/len(mean)*PENALTY
    require(ridge > 0 and np.isfinite(ridge),'Degenerate appearance')
    beta = np.linalg.solve(covariance+np.eye(len(mean))*ridge,slope)
    weight = np.r_[beta,base-mean @ beta]
    row = np.divide(good,seen,out=np.full(len(seen),base),where=seen > 0)
    return weight.astype(np.float32), row.astype(np.float32), int(n), float(ridge)


def predict(fpn, coefficient):
    """No target, split metadata or teacher input."""
    if fpn.shape != (6,256,16,44) or coefficient.shape != (257,):
        raise ValueError('Expected a single six-camera FPN and a linear probe')
    return torch.nn.functional.linear(fpn.permute(0,2,3,1),coefficient[:-1][None],
                                      coefficient[-1:]).squeeze(-1).clamp(0.,1.)


def read(info,folder=OUTPUT):
    meta = json.loads((folder/'summary.json').read_text())
    require(meta['identity'] == info and meta['sha256'] == reg.digest(folder/'weights.npz'),
            'Unverified training probe')
    with np.load(folder/'weights.npz',allow_pickle=False) as f:
        weights = torch.from_numpy(f['weight'])
        row = torch.from_numpy(f['row']).view(-1,6,16,1)
    require(weights.shape == (len(set(info['fold'].values())),257) and len(row)==len(weights)
            and torch.isfinite(weights).all() and torch.isfinite(row).all(), 'Invalid classifier')
    return weights,row


@torch.inference_mode()
def run(root,out):
    require(not out.exists(),'Use a fresh output directory')
    ds,table,fpn,info = load_training(root)
    targets = []
    groups = defaultdict(lambda:[np.zeros((257,257)),np.zeros(257),np.zeros(96),np.zeros(96)])
    for j,t in enumerate(ds.indices):
        k = torch.from_numpy(table['K'][t:t+1])
        pose = torch.from_numpy(table['lidar'][t:t+1])
        xyz = space.frustum(k,pose)
        geometry = geom.Geometry('lidar',xyz,pose[0],1.,True)
        label = geom.first(geometry,geom.flatten(xyz),*ds.targets(j)).cls
        live = label >= 0
        ground = (label >= 11) & (label <= 14)
        targets.append((live,ground))
        x = fpn[t].permute(0,2,3,1).reshape(-1,256).numpy()[live]
        design = np.column_stack((x,np.ones(len(x))))
        group = groups[info['fold'][ds.scenes[j]]]
        group[0] += design.T @ design
        group[1] += design.T @ ground[live].astype(np.float64)
        group[2] += live.reshape(96,44).sum(1)
        group[3] += ground.reshape(96,44).sum(1)
    params,rows,proof = [],[],[]
    for fold in sorted(groups):
        w,r,n,ridge = solve(groups,fold)
        params.append(w)
        rows.append(r)
        test = sorted(k for k,v in info['fold'].items() if v == fold)
        train = sorted(k for k,v in info['fold'].items() if v != fold)
        proof.append(dict(fold=fold,fit=train,held_out=test,fit_observations=n,ridge=ridge))
    params, rows = np.array(params),np.array(rows)
    results = defaultdict(lambda:np.zeros(7,np.float64))
    for j,t in enumerate(ds.indices):
        scene = ds.scenes[j]
        fold = info['fold'][scene]
        live,truth = targets[j]
        score = predict(fpn[t],torch.from_numpy(params[fold])).flatten().numpy()
        prior = np.repeat(rows[fold],44)
        for name,value in [('appearance',score),('row',prior)]:
            p,y = value[live].astype(np.float64),truth[live]
            stats = np.array([len(y),y.sum(),((p-y)**2).sum(),((p >= .5)==y).sum(),
                              ((p >= .5)&y).sum(),(p >= .5).sum(),p.sum()])
            for key in (scene,'total'):
                results[key,name] += stats
    out.mkdir(parents=True)
    np.savez(out/'weights.npz',weight=params,row=rows)
    with (out/'scores.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(('scene','predictor','n','positive','squared_error','correct','tp','predicted','mass'))
        for key,stats in sorted(results.items()):
            writer.writerow((*key,*stats))
    sources = {Path(x.__file__).name:reg.digest(Path(x.__file__)) for x in (geom,space,cache,exact,reg)}
    result = dict(identity=info,sha256=reg.digest(out/'weights.npz'),penalty=PENALTY,proof=proof,code=sources)
    (out/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    read(info,out)
    print(info['fold'],results['total','appearance'],results['total','row'])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=OUTPUT)
    args = parser.parse_args()
    run(args.root.resolve(),args.out)
