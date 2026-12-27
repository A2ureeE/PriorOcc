"""Sensitivity of VRU cohort coverage to voxel-center vs box intersection."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import witness_v271 as w
boxes,want,digest = w.boxes,w.require,w.digest
OUT = Path('experiment_reports/v271_overlap')


def overlap(delta,rotation,size,half=.2):
    """Exact box SAT in anchor axes, including all nine edge cross products."""
    axes = np.eye(3)
    normals = np.vstack((axes,rotation.T,np.cross(axes[:,None,:],rotation.T[None]).reshape(-1,3)))
    normals = normals[np.linalg.norm(normals,axis=1)>1.e-9]
    bound = half*np.abs(normals).sum(1)+np.abs(normals@rotation)@(.5*np.asarray(size))
    return (np.abs(delta@normals.T)<=bound+1.e-7).all(1)


def find(ego,grid,items,c):
    center = (grid+.5)*boxes.STEP+boxes.ORIGIN
    world = boxes.world_centres(grid,ego)
    actual = np.zeros(len(grid),np.int32)
    exact = actual.copy()
    loose = actual.copy()
    for box in items.values():
        if box['cls']!=c:
            continue
        rot = ego[:3,:3].T@boxes.source._quat_to_rot(box['rotation'])
        pos = (box['translation']-ego[:3,3])@ego[:3,:3]
        size = np.array(box['size'])[[1,0,2]]
        actual += boxes.inside(world,box)
        exact += overlap(center-pos,rot,size)
        loose += overlap(center-pos,rot,size,.4)
    want((actual<=exact).all() and (exact<=loose).all(),'Inconsistent intersection')
    return dict(total=len(grid),center=int((actual==1).sum()),inside=int((actual>0).sum()),
                touch=int((exact>0).sum()),unique=int((exact==1).sum()),wide=int((loose>0).sum()))


def main(args):
    torch.set_num_threads(1)
    want(not args.out.exists(),'Fresh run required')
    data,pack = w.cache.x.f.labels.open_train()
    gt,vis = w.previous.t.train.score_targets(pack,data.ids)
    poses,items = w.annotations(pack,data)
    counts = []
    for j,i in enumerate(data.ids):
        for c in w.TYPES:
            pts = np.argwhere(vis[i].numpy()&(gt[i].numpy()==c))
            if len(pts):
                counts.append(dict(j=j,scene=data.scenes[j],cls=c,**find(poses[j],pts,items[j],c)))
    results = []
    for c in w.TYPES:
        for scene in ['all',*sorted(set(data.scenes))]:
            rows = [a for a in counts if a['cls']==c and (scene=='all' or a['scene']==scene)]
            if rows:
                results.append(dict(cls=c,scope=scene,**{key:sum(v[key] for v in rows)
                    for key in ['total','center','inside','touch','unique','wide']}))
    args.out.mkdir(parents=True)
    w.report.write(args.out/'scores.csv',results)
    w.report.write(args.out/'frames.csv',counts)
    paths = [Path(__file__),Path(w.__file__),w.OUT/'checks.json']
    rec = dict(inputs={str(k):digest(k) for k in paths},outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args())
