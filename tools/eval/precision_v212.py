"""Audit world-pose precision *before* relative transforms and both archived v211 geometries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import reference_audit_v212 as audit, tables_v211 as archive

g, reg, ref, require = audit.g, audit.reg, audit.ref, audit.require


def cast_last(raw):
    """Old archive order, computed from source rather than reading an obsolete cache."""
    world = raw['world']
    poses = np.linalg.inv(world[0]) @ world[:6] @ raw['static']
    return torch.as_tensor(poses, dtype=torch.float32)


def with_pose(k, pose):
    d,v,u = torch.meshgrid(torch.arange(1.,45.,.5),torch.linspace(0.,255.,16),
                           torch.linspace(0.,703.,44),indexing='ij')
    inputs = torch.stack([u*(1./.44)*d,(v+140.)*(1./.44)*d,d],-1)
    axes = pose[:,:3,:3] @ torch.linalg.inv(k)
    points = inputs.view(1,-1,3) @ axes.transpose(1,2) + pose[:,None,:3,3]
    return points.reshape(6,88,16,44,3)


def drift(a,b):
    """All valid token-address pairs. Invalid in both routes means there is no destination."""
    delta = (a-b).abs().amax(-1).numpy()
    x,y = g.partition(a),g.partition(b)
    row = dict(n=delta.size, xyz_diff=int((delta>0).sum()), xyz_total=float(delta.sum(dtype=np.float64)))
    for key, u, v in [('public',x.truncate,y.truncate), ('floor',x.strict,y.strict)]:
        row.update({key+'_retained':int(u.sum()),key+'_enter':int((~u & v).sum()),
                    key+'_leave':int((u & ~v).sum()),
                    key+'_switch':int((u & v & (x.index != y.index)).sum())})
    return row, float(delta.max())


def compare_hits(a,b):
    known = a.cls >= 0
    dynamic = np.isin(a.cls,g.DYNAMIC)
    same = b.voxel == a.voxel
    return dict(rays=len(known), visible=int(known.sum()), gain=int((~known & (b.cls >= 0)).sum()),
                lost=int((known & (b.cls < 0)).sum()), voxel_changed=int((known & ~same).sum()),
                class_changed=int((known & (a.cls != b.cls)).sum()),
                depth_changed=int((known & ((b.cls < 0) | (a.d != b.d))).sum()),
                dynamic=int(dynamic.sum()), dynamic_class_changed=int((dynamic & (a.cls != b.cls)).sum()))


@torch.inference_mode()
def run(root, tables, out):
    require(not out.exists(), 'Use a fresh output file')
    reg.windows.worker_init(0)
    ds, raw = audit.exact.train(root)
    rows = archive.open_geometry('train',tables)
    anchors = {t:j for j,t in enumerate(ds.indices)}
    stats, peaks = defaultdict(Counter), Counter()
    for t, info in enumerate(ds.infos):
        token,scene = info['token'],info['scene_name']
        require(token == rows['tokens'][t] and scene == rows['scenes'][t], 'Wrong archive key')
        r = raw.frame(token)
        k = torch.from_numpy(rows['K'][t])
        data = ds.targets(anchors[t]) if t in anchors else None
        for mode, candidates in [('public',[('cast_last',cast_last(r)),
                                           ('archive_public',torch.from_numpy(rows['public'][t]))]),
                                 ('lidar',[('archive_lidar',torch.from_numpy(rows['lidar'][t]))])]:
            raw_k, pose = ref.calibration(r,mode,'cpu')
            require(torch.equal(k,raw_k),'Wrong original intrinsics')
            xyz = ref.frustum(r,mode,'cpu')
            if not torch.equal(xyz,with_pose(k,pose)):
                raise ValueError('Numerical frustum order changed')
            baseline = g.Geometry(mode,xyz,pose,1.,True)
            points = g.flatten(xyz)
            reference = g.first(baseline,points,*data) if data is not None else None
            for key, candidate in candidates:
                delta = float((pose-candidate).abs().max())
                if key == 'archive_public':
                    require(delta == 0., 'v211 public pose no longer matches v207')
                peaks[key+'_pose'] = max(peaks[key+'_pose'],delta)
                if delta == 0.:
                    alternate = xyz
                    other = points
                else:
                    alternate = with_pose(k,candidate)
                    other = g.flatten(alternate)
                row, peak = drift(points,other)
                peaks[key+'_xyz_m'] = max(peaks[key+'_xyz_m'],peak)
                item = dict(frames=1, different=int(delta>0.), **row)
                if reference is not None:
                    obj = g.Geometry(key,alternate,candidate,1.,True)
                    observed = g.first(obj,other,*data) if delta else reference
                    item.update(anchors=1, **compare_hits(reference,observed))
                for split in (scene,'total'):
                    stats[key+'_'+split].update(item)
    require(len(ds.infos) == len(rows['tokens']) and stats['archive_public_total']['rays'] == len(ds)*g.RAYS,
            'Missing training identity')
    paths = (Path(__file__),Path(g.__file__),Path(ref.__file__),Path(archive.__file__),
             tables/'geometry.json',tables/'train_geometry.npz')
    result = dict(train=ds.identity,source_sha256={p.name:reg.digest(p) for p in paths},maxima=peaks,
                  totals=dict(stats))
    with out.open('x') as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    print(peaks,{k:v for k,v in stats.items() if k.endswith('_total')})


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--tables',type=Path,default=archive.ROOT)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    run(a.root.resolve(),a.tables,a.out)
