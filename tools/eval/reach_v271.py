"""Score actual target VRU voxels and the evidence the four origins could supply.

All label, box and true-pose lookups are diagnostics. No activation,
motion proposal, parameter, split or backpropagation depends on them.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import witness_v271 as study
t,boxes,cache = study.previous.t,study.boxes,study.cache
require,digest = study.require,study.digest
ROOT = Path('experiment_reports/v271_reach')
DIMS = (200,200,16)


def paired_world(world,start,finish):
    a,b = (boxes.source._quat_to_rot(item['rotation']) for item in (start,finish))
    return (world-finish['translation'])@b@a.T+start['translation']


def locate(world,pose):
    index = boxes.grid_index(world,pose)
    valid = ((index>=0)&(index<np.array(DIMS))).all(1)
    out = np.full(len(index),-1,np.int64)
    out[valid] = np.ravel_multi_index(index[valid].T,DIMS)
    return out


def present(field,ids,c):
    # Missing sites cannot count as correct at a target, including ids=-1.
    return (ids>=0)&(field.ravel()[np.maximum(ids,0)]==c)


def actual(field,ids,c):
    return np.logical_or.reduce([present(source,loc,c) for source,loc in zip(field,ids)])


def measure(source,c,j,k,key,y,grid,looks,poses,items,gap):
    # Keep the same universe for every column. If an annotation is missing,
    # an identity-dependent test has no witness, with no static fallback.
    target,world = source
    coord = grid[target//16,:2]
    a,b = (coord*16+(target%16)[:,None]).T
    loc = a,b,target,target
    frozen = locate(world,poses[j])
    absent = np.full_like(target,-1)
    exact = last = absent
    age = 0.
    matched = key in items[j] and key in items[j+k]
    supported = matched and key in items[j-1]
    if matched:
        start = items[j][key]
        end = items[j+k][key]
        exact = locate(paired_world(world,start,end),poses[j])
        age = np.linalg.norm(np.asarray(end['translation'])[:2]-start['translation'][:2])
        if supported:
            d = np.array(start['translation'])-items[j-1][key]['translation']
            last = locate(world-(.5*k/gap)*d,poses[j])
    now,prev = y
    p,q = looks
    return dict(sites=len(target),matched=int(matched)*len(target),past_box=int(supported)*len(target),
                far=int(matched and age>.4)*len(target),classified=int(present(p,a,c).sum()),
                available=int(actual([p,q,p,q],loc,c).sum()),
                world=int(present(now,a,c).sum()),visible=int(actual([now,prev,now,prev],loc,c).sum()),
                true_pose=int(present(now,frozen,c).sum()),true_pose_pred=int(present(p,frozen,c).sum()),
                past_velocity=int(present(now,last,c).sum()),past_velocity_pred=int(present(p,last,c).sum()),
                actual_motion=int(present(now,exact,c).sum()),actual_motion_pred=int(present(p,exact,c).sum()),
                motion_or_static=int((present(now,exact,c)|present(now,frozen,c)).sum()),
                motion_or_static_pred=int((present(p,exact,c)|present(p,frozen,c)).sum()))


def tally(rows,tag):
    keys = list(rows[0])[5:]
    out = []
    for c in study.TYPES:
        for scope in ['all',*sorted(set(r['scene'] for r in rows))]:
            for k in range(5):
                group = [r for r in rows if r['cls']==c and (not k or r['step']==k)
                         and (scope=='all' or scope==r['scene'])]
                if not group:
                    continue
                n = sum(v['sites'] for v in group)
                out.append(dict(cls=c,scope=scope,step=k,**{key:sum(v[key] for v in group) for key in keys}))
                require(n==out[-1]['sites'],'Broken aggregate')
                require(all(0<=out[-1][key]<=n for key in keys),'Impossible numerator')
    for c in study.TYPES:
        denom = sum(r['sites'] for r in rows if r['cls']==c)
        require(denom==tag[c],'Different from evaluation mask')
    return out


def main(args):
    torch.set_num_threads(1)
    require(not args.out.exists(),'Fresh result only')
    data,pack = cache.x.f.labels.open_train()
    gt,mask = t.train.score_targets(pack,data.ids)
    poses,items = study.annotations(pack,data)
    points,_ = study.sources(data,gt,mask,poses,items)
    meta = cache.read('train')
    denom = {c:0 for c in study.TYPES}
    rows = []
    for j,i in enumerate(data.ids):
        current = cache.load('train',j,meta)['labels'].numpy()
        target = np.where(mask[i].numpy(),gt[i].numpy(),255)
        if j in data.anchors:
            require(data.scenes[j]==data.scenes[j-1]==data.scenes[j+4],'Crossed recording')
            pose = t.get_pose(data.geometry,j)
            for k in range(1,5):
                grid = t.fp.indices(pose,k,200,200,'cpu').numpy()
                for key,(c,ids,world) in points[j+k].items():
                    scores = measure((ids,world),c,j,k,key,(target,older),grid,(current,old),
                                     poses,items,data.geometry['gaps'][j,-1])
                    rows.append(dict(frame=j,scene=data.scenes[j],step=k,cls=c,track=key,**scores))
                idx = data.ids[j+k]
                h = np.bincount(gt[idx].numpy()[mask[idx].numpy()],minlength=18)
                for c in study.TYPES:
                    denom[c] += int(h[c])
        older,old = target,current
    results = tally(rows,denom)
    args.out.mkdir(parents=True)
    study.report.write(args.out/'all.csv',results)
    study.report.write(args.out/'events.csv',rows)
    inputs = [Path(__file__),Path(study.__file__),study.OUT/'checks.json',cache.OUT,Path(t.fp.__file__)]
    record = dict(inputs={str(p):digest(p) for p in inputs},targets=denom,
                  outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    main(p.parse_args())
