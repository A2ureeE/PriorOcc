"""Does speed bias suppress motion when the held-out traffic is faster?

Train on exactly the same groups and labels as v268. Remove location gap
and speed features without ever changing the candidate set or labels.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import sys
import time
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import measure_v268 as probe
fit,old,rank = probe.fit,probe.old,probe.fit.rank
require,digest = probe.require,probe.digest
ROOT = Path('experiment_reports/v269_error')
WORK = Path('work_dirs/v269')
ARMS = ('context','norate','relative','intrinsic','exchange','aligned','wrong','rgb','center','short','shortrel')


def design(obs,frames,fold,mode):
    if mode not in ARMS:
        raise ValueError('Invalid intervention')
    name = {'aligned':'presence','wrong':'wrong','center':'center','rgb':'rgb',
            'short':'pair','shortrel':'pair'}.get(mode,'context')
    batch = rank.pack(obs,frames,fold,name)
    x = batch.features
    if mode in ('short','context'):
        return batch
    if mode=='norate':
        x[:,:,[1,14,15]] = 0.
        return batch
    size = x[:,:,5].clamp_min(.4)
    # Relative ranking is unchanged by uniform conversion of the velocity units.
    if mode in ('relative','shortrel'):
        x[:,:,14:16] /= size.unsqueeze(-1)
        x[:,:,19] = x[:,:,19]*x[:,:,0]/size
        x[:,:,1] = 0.
        return batch
    # Only the change in evidence, shape, temporal and appearance consistency.
    x[:,:,[1,2,3,4,5,14,15,19]] = 0.
    if mode!='intrinsic':
        # A weak match must beat other choices on the same observed foreground.
        compared = x[:,:,[6,7,12,13,16,17,20,21]]
        mask = batch.mask.clone()
        mask[:,0] = False
        denom = mask.sum(1,keepdim=True).clamp_min(1).float()
        local = (compared*mask[...,None]).sum(1)/denom
        x[:,:,[1,2,3,4,5,14,15,19]] = (compared-local[:,None])*mask[...,None]
    return batch


def main(args):
    torch.set_num_threads(1)
    root = args.out/'train'
    require(not root.exists() and not args.work.exists(),'Fresh results only')
    obs,manifest = fit.camera.read()
    base,meta = fit.read()
    events,truth = fit.boxes.read('train')
    estimates,info = {},{}
    start = time.monotonic()
    for fold in range(4):
        rec = meta['folds'][str(fold)]
        train,valid = rec['training'],rec['valid']
        target = rank.targets(obs,train,events,truth)
        folder = args.work/str(fold)
        folder.mkdir(parents=True)
        for j in valid:
            require(manifest['stream'][str(j)]['fold']==fold and j not in estimates,'Crossed fold')
            estimates[j] = np.full((2,len(ARMS),3,len(obs[j]['kind']),2),np.nan,np.float32)
        section = {}
        for idx,mode in enumerate(ARMS):
            a = design(obs,train,fold,mode)
            b = design(obs,valid,fold,mode)
            require(not set(a.rows).intersection(b.rows),'Wrong training origins')
            for seed in fit.SEEDS:
                model,losses = rank.fit(a,target,seed)
                path = folder/f'{mode}_{seed}.pt'
                torch.save(model.state_dict(),path)
                result,_ = rank.estimate(model,b)
                for (j,r),y in zip(b.rows,result):
                    estimates[j][seed,idx,:,r] = y
                    if mode in ('short','context'):
                        n = meta['arms'].index('pair' if mode=='short' else 'context')
                        np.testing.assert_array_equal(base[j][n,seed,:,r],y)
                section[f'{mode}_{seed}'] = dict(sha=digest(path),loss=losses[-1])
        info[fold] = section
        print(fold,round(time.monotonic()-start,2),flush=True)
    require(set(base)==set(estimates) and all(np.isfinite(x).all() for x in estimates.values()),'Missing estimates')
    rows = defaultdict(list)
    names = ['still']+[arm+'_'+k for arm in ARMS for k in fit.READOUTS]
    for j,batch in sorted(events.items()):
        n = len(obs[j]['kind'])
        packet = estimates[j].reshape(2,-1,n,2)
        packet = np.pad(packet,((0,0),(0,0),(0,1),(0,0)))
        for item in batch:
            src = fit.boxes.section(item,'source',truth)
            loc = obs[j]['index'].ravel()[src//16]
            values = np.pad(packet[:,:,loc],((0,0),(1,0),(0,0),(0,0)))
            gt = np.array([item['dx'],item['dy']])
            step = item['step']
            v = old.metrics(values.reshape(-1,len(src),2),gt,.5*step)
            rows[(step,item['cls'],item['kind'])].append((item,v.reshape(2,len(names),-1).mean(0)))
    root.mkdir(parents=True)
    old.report.write(root/'results.csv',old.tables(rows,names))
    np.savez_compressed(root/'held.npz',**{str(j):v for j,v in estimates.items()})
    paths = [Path(__file__),Path(old.__file__),fit.OUT/'record.json',fit.camera.OUT,fit.boxes.OUT]
    data = dict(inputs={str(x):digest(x) for x in paths},outputs={p.name:digest(p) for p in root.iterdir()},
                arms=ARMS,readouts=fit.READOUTS,seeds=fit.SEEDS,training=info)
    (root/'record.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
