"""Store only causal car/pedestrian evidence from v130 outer-fold students.

Decisions for an entire frame are computed from RGB-derived spatial scores
and measured odometry. No label, box or future pose participates in caching.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import motion_outer_v130 as m
from tools.eval import summarize_v169 as audit


def restore(pack,folder,fold,seed):
    student = json.loads((folder/'student.json').read_text())
    meta = student['protocol']
    p = folder/'student.pth'
    raw = json.loads((folder/'heads.json').read_text())[fold]
    test = set(m.FOLDS[fold])
    if (student['sha256']!=audit.digest(p) or meta['fold']!=fold or meta['seed']!=seed
        or meta['student']!=m.probe.MODEL or meta['epochs']!=6 or meta['motion_epochs']!=20
        or set(meta['test_scenes'])!=test or set(raw['test'])!=test
        or set(raw['train'])!=set(m.SCENES)-test or set(meta['train_scenes'])!=set(raw['train'])
        or any(pack['scenes'][j] in test for j in meta['train'])):
        raise ValueError('Unmatched outer-fold student')
    model = m.bench.RealV7BenchModel(m.probe.MODEL,pack['depth_w'],pack['depth_b'])
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
    if not model.student or model.requires_prior:
        raise ValueError('Need a frozen RGB student')
    v = m.probe.velocities()
    scorer = m.probe.Scorer(v)
    names = dict(scorer.named_parameters())
    if set(names)!=set(raw['parameters']):
        raise ValueError('Wrong velocity head')
    with torch.no_grad():
        for name,p in names.items():
            p.copy_(torch.tensor(raw['parameters'][name]))
    return model.eval(),scorer.eval(),v


def spatial_observation(obs):
    # The v130 descriptor contains pre-lift prior and image context at
    # z=1 m. Only read sampled appearance for independent top-1 sources.
    now = m.tp.normalized(obs.raw)
    label = now.argmax(-1)
    xy = ((label==4)|(label==7)).any(-1).nonzero()
    i,j = xy.T
    desc = obs.desc[0,4:-1,j,i].T
    scores = now[..., [4,7]]
    hard = label[i,j,:]
    return now,xy,dict(xy=xy.short().numpy(),scores=scores[i,j].half().numpy(),
                       label=hard.byte().numpy(),camera=desc.half().numpy(),
                       peak=scores.amax(2).half().numpy())


@torch.no_grad()
def extract(data,out,seed,fold):
    start = time.monotonic()
    root = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    model,head,basis = restore(data.pack,root,fold,seed)
    archive = out/f'{fold}_{seed}'
    archive.mkdir(exist_ok=False,parents=True)
    sources = (root/'student.pth',root/'student.json',root/'heads.json',Path(__file__),
               Path(m.__file__),Path(m.tp.__file__),Path(m.probe.__file__))
    hashes = {str(p):audit.digest(p) for p in sources}
    frames = {}
    old_time = 0.
    for obs in m.observe(data,model,m.FOLDS[fold]):
        now,xy,arrays = spatial_observation(obs)
        if obs.j in data.anchors:
            before = time.monotonic()
            points,velocity,weight = m.tp.estimate(now,obs.desc,obs.history,data.times[obs.i],
                                                   obs.delta,basis,head)
            old_time += time.monotonic()-before
            if not torch.equal(points,xy):
                raise ValueError('Different selected sources')
            arrays['velocity'] = velocity.numpy()
            arrays['weight'] = weight.numpy()
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError('Nonfinite spatial evidence')
        path = archive/f'{obs.i}.npz'
        np.savez(path,**arrays)
        frames[obs.i] = dict(scene=obs.scene,pillars=len(xy),anchor=obs.j in data.anchors,
                             sha256=audit.digest(path))
        if len(frames)%25==0:
            print(seed,fold,len(frames),round(time.monotonic()-start,2),flush=True)
    if set(frames)!={i for i in data.ids if data.pack['scenes'][i] in m.FOLDS[fold]}:
        raise ValueError('Incomplete held-out coverage')
    report = dict(seed=seed,fold=fold,inputs=hashes,frames=frames,threads=torch.get_num_threads(),
                  seconds=time.monotonic()-start,legacy_estimation_seconds=old_time,
                  torch=str(torch.__version__))
    (archive/'cache.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('complete',seed,fold,round(report['seconds'],2),round(old_time,2),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('work_dirs/v174_shapes'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=[0,1])
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    data = m.load_data()
    for seed in args.seeds:
        for fold in args.folds:
            extract(data,args.out,seed,fold)
