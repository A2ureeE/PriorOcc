"""Produce all motion estimates first. No per-instance data or labels here."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import match_v266 as m, observations_v266 as cache, transport_v210 as old
require,digest,t = cache.require,cache.digest,cache.x.t
OUT = Path('experiment_reports/v266_flow')
WORK = Path('work_dirs/v266_flow')


def component(packet):
    """Translate the compact camera archive into the earlier shape baseline."""
    y = packet['labels']
    ij = (y==4).any(2).nonzero()
    idx = tuple(ij.T)
    prob = torch.stack((packet['car'][idx],packet['ped'][idx]),2)
    parts = old.shape.components(dict(xy=ij.numpy(),label=y[idx].numpy(),
        scores=prob.numpy(),camera=np.zeros((len(ij),1))),4)
    return old.Frame(ij,parts,packet['car'].amax(2).numpy())


def reference(now,prev,pose,dt):
    action = old.link(now,prev,pose,dt)[0]
    field = torch.zeros(200,200,2)
    valid = action.group>=0
    xy = action.xy[valid]
    field[tuple(xy.T)] = action.velocity[action.group[valid]]
    return field


def files():
    paths = [Path(v.__file__) for v in (m,cache,old,old.shape,t)]+[cache.OUT,Path(__file__)]
    return {str(k):digest(k) for k in paths}


def read(name,root=OUT):
    info = json.loads((root/(name+'.json')).read_text())
    require(info['files']==files() and info['subset']==name,'Changed motion inputs')
    return info


def load(name,info,j,root=WORK):
    path = root/name/(str(j)+'.npz')
    require(info['frames'][str(j)]['sha']==digest(path),'Corrupt field')
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    folder = args.work/args.name
    report = args.out/(args.name+'.json')
    require(not folder.exists() and not report.exists(),'Use new output')
    poses,_ = t.cache.load(args.name)
    objects = cache.read(args.name)
    folder.mkdir(parents=True)
    args.out.mkdir(exist_ok=True,parents=True)
    history,records,arms = None,{},[]
    begin = time.monotonic()
    for j,row in enumerate(objects['frames']):
        require(row['token']==poses['tokens'][j] and row['scene']==poses['scenes'][j],'Wrong frame')
        if not j or row['scene']!=poses['scenes'][j-1]:
            history = None
        packet = cache.load(args.name,j,objects)
        current = m.frame(packet),component(packet)
        if history is not None:
            pose = t.fp.tr.fc.planar(poses['prev2cur'][j,-1])
            dt = float(poses['gaps'][j,-1])
            start = time.monotonic()
            values = m.solve(current[0],history[0],pose,dt)
            elapsed = time.monotonic()-start
            base = reference(current[1],history[1],pose,dt)
            if arms:
                require(arms==list(values),'Motion treatments changed')
            arms = list(values)
            flow = torch.stack([v.flow for v in values.values()])
            quality = torch.stack([v.evidence for v in values.values()])
            require(torch.isfinite(flow).all() and torch.isfinite(quality).all()
                    and flow.norm(dim=-1).max()<=15.601 and quality.min()>=0.,'Invalid flow')
            path = folder/(str(j)+'.npz')
            np.savez_compressed(path,flow=flow.numpy(),evidence=quality.numpy(),base=base.numpy())
            records[j] = dict(sha=digest(path),ms=elapsed*1000.,token=row['token'])
        history = current
        if j%20==0:
            print(j,round(time.monotonic()-begin,2),flush=True)
    require(len(records)==len(objects['frames'])-len(set(poses['scenes'])),'Missing causal pair')
    report.write_text(json.dumps(dict(subset=args.name,frames=records,arms=arms,
        files=files(),elapsed=time.monotonic()-begin),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--name',choices=['train','test'],default='train')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
