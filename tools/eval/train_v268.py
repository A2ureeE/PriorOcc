"""Four held-out logs, with no passage of held-out labels into either fit."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import proposals_v268 as camera, rank_v268 as rank, sites_v266 as boxes
x,digest,require = camera.x,camera.digest,camera.require
OUT = Path('experiment_reports/v268')
WORK = Path('work_dirs/v268')
SEEDS = (0,1)
READOUTS = ('max','mean','medoid')


def signatures():
    return {str(p):digest(p) for p in [Path(__file__),Path(rank.__file__),Path(camera.__file__),camera.OUT,
                                    boxes.OUT,Path(boxes.__file__),camera.context.OUT]}


def read(out=OUT):
    record = json.loads((out/'record.json').read_text())
    require(record['inputs']==signatures(),'Modified motion scoring')
    path = out/'held.npz'
    require(record['predictions']==digest(path),'Corrupt forecasts')
    with np.load(path,allow_pickle=False) as data:
        return {int(k):data[k] for k in data.files},record


def train_one(source,labels,train,hold,fold,arm,seed,folder):
    a = rank.pack(source,train,fold,arm)
    b = rank.pack(source,hold,fold,arm)
    require(not (set(a.rows)&set(b.rows)) and not (set(b.rows)&set(labels)),'Leakage across recordings')
    model,losses = rank.fit(a,labels,seed)
    path = folder/f'{arm}_{seed}.pt'
    torch.save(model.state_dict(),path)
    loaded = rank.Rank()
    loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    forecast,prob = rank.estimate(model,b)
    restored,_ = rank.estimate(loaded.eval(),b)
    np.testing.assert_array_equal(forecast,restored)
    require(np.isfinite(forecast).all() and np.linalg.norm(forecast,axis=-1).max()<=31.201,'Velocity bound')
    return b.rows,forecast,dict(sha=digest(path),loss=losses,observed=len(a.rows),
                                labels=len(labels),held=len(b.rows),p_still=float(prob.mean()))


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Use a fresh run')
    data,_ = x.f.labels.open_train()
    features,meta = camera.read()
    folds = x.outer.grouping(data)
    sites,points = boxes.read('train')
    require(set(features)==data.anchors and len(set(args.arms))==len(args.arms),'Wrong frame bank')
    for j,v in features.items():
        lag = v['geometry'][:,0]
        gap = data.geometry['gaps'][j]
        require(gap[1]<.75<gap.sum() and (np.isclose(lag,gap[1])|np.isclose(lag,gap.sum())).all(),
                'Ambiguous age')
    start = time.monotonic()
    predictions,info = {},{}
    for fold in range(4):
        train,hold = x.outer.split(data,folds,fold)
        learn = [j for j in train if j in data.anchors]
        valid = [j for j in hold if j in data.anchors]
        for j in valid:
            require(meta['stream'][str(j)]['fold']==fold and j not in predictions,'Wrong motion fold')
            predictions[j] = np.full((len(args.arms),len(SEEDS),len(READOUTS),len(features[j]['kind']),2),
                                      np.nan,np.float32)
        labels = rank.targets(features,learn,sites,points)
        root = args.work/str(fold)
        root.mkdir(parents=True)
        record = {}
        for n,arm in enumerate(args.arms):
            for seed in SEEDS:
                rows,values,fit = train_one(features,labels,learn,valid,fold,arm,seed,root)
                for (j,r),value in zip(rows,values):
                    predictions[j][n,seed,:,r] = value
                record[f'{arm}_{seed}'] = fit
            print(fold,arm,round(time.monotonic()-start,2),flush=True)
        info[fold] = dict(training=learn,valid=valid,models=record)
    require(set(predictions)==data.anchors and all(np.isfinite(v).all() for v in predictions.values()),
            'Missing held-out velocity')
    args.out.mkdir(parents=True)
    file = args.out/'held.npz'
    np.savez_compressed(file,**{str(k):v for k,v in predictions.items()})
    rec = dict(inputs=signatures(),predictions=digest(file),folds=info,arms=args.arms,
               seeds=SEEDS,decisions=READOUTS,elapsed=time.monotonic()-start)
    (args.out/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=rank.ARMS,default=rank.ARMS)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
