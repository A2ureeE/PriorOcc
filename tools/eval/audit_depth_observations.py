"""Check how nearest laser samples represent actual quadrant surface targets.

Only fold 5 training sensors. Compare on identical subsets, distinguish the
nearest return over a whole 16x16 cell from the sample nearest to the centre
of the evaluated 8x8 quadrant in image coordinates. Returns are not labels
of free volume, and neither source is exact per-pixel ground truth.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.audit_priorocc_mini_inputs import source
from tools.eval.forecast_priorocc_mini import DYNAMIC


def samples(rec, poses):
    xyz = np.fromfile(rec['lidar_path'],np.float32).reshape(-1,5)[:,:3]
    homogeneous = np.concatenate((xyz,np.ones((len(xyz),1),np.float32)),1)
    ego = (rec['lidar_s2e'] @ homogeneous.T).T
    # All mini keyframes have original size 900x1600. Confirm equality with
    # the externally constructed nearest-depth cache before using any row.
    visible = []
    for camera,(cam,pose) in enumerate(zip(rec['cams'],poses)):
        points = (np.linalg.inv(pose) @ ego.T).T[:,:3]
        k = cam['K']
        x,y,z = points[(points[:,2]>=b.D_MIN)&(points[:,2]<b.D_MAX)].T
        u = (k[0,0]*x/z+k[0,2]+.5)*(704/1600)
        v = (k[1,1]*y/z+k[1,2]+.5)*(256/900)
        inside = (u>=0)&(u<704)&(v>=0)&(v<256)
        view = np.full(inside.sum(),camera,np.int64)
        visible.append((view,u[inside],v[inside],z[inside]))
    return tuple(np.concatenate(x) for x in zip(*visible))


def summarize(view, u, v, z, n=6*16*44):
    col,row = (u/8).astype(np.int64),(v/8).astype(np.int64)
    pixel = (view*16+row//2)*44+col//2
    quad = 2*(col%2)+(row%2)
    slot = quad*n+pixel
    if np.any((slot<0)|(slot>=4*n)):
        raise ValueError('Invalid projected cell')
    qmin = np.full(4*n,np.inf,np.float32)
    np.minimum.at(qmin,slot,z)
    # Index first by quadrant, then distance to its centre, then optical Z.
    dist = (u-(8*col+4))**2+(v-(8*row+4))**2
    order = np.lexsort((z,dist,slot))
    first = order[np.unique(slot[order],return_index=True)[1]]
    center = np.full(4*n,np.inf,np.float32)
    center[slot[first]] = z[first]
    return qmin.reshape(4,n), center.reshape(4,n)


def add(totals, scene, hits, raw):
    dd,cls = hits
    target = b.D_MIN + (dd+.5)*b.D_STEP
    valid = cls>=0
    qmin,center = raw
    near = np.broadcast_to(qmin.min(0),dd.shape)
    shared = valid & np.isfinite(center)
    mixed = np.any(valid[:,None]&valid[None]&(cls[:,None]!=cls[None]),axis=(0,1))
    groups = dict(all=valid,road=cls==11,dynamic=np.isin(cls,DYNAMIC),pedestrian=cls==7,
                  mixed=valid&mixed[None],far=valid&(target>=20))
    for group,use in groups.items():
        for subset, method, sample in (('any','minimum',near),
                                       ('matched','minimum',near),('matched','quadrant',qmin),
                                       ('matched','center',center)):
            mask = use & (shared if subset=='matched' else np.isfinite(near))
            delta = sample[mask]-target[mask]
            absd = np.abs(delta)
            row = np.array([use.sum(),len(delta),delta.sum(),absd.sum(),(delta<-1).sum(),
                            (delta>1).sum(),(absd<=1).sum(),(absd<=.25).sum()])
            for scope in (scene,'all'):
                totals[scope,group,subset,method] += row


def validate_nearest(qmin,reference):
    nearest = qmin.min(0)
    nearest[~np.isfinite(nearest)] = 0
    if not np.array_equal(nearest,reference.reshape(-1)):
        raise ValueError('The raw laser projections differ from cached supervision')


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    pack = b.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    ids, _ = b.scene_split(pack['scenes'],5)
    records = source.build_index()
    totals = defaultdict(lambda:np.zeros(8))
    for i in ids:
        rec = records[i]
        if rec['gt_path']!=pack['gt_paths'][i] or rec['scene']!=pack['scenes'][i]:
            raise ValueError('Camera and supervision identity mismatch')
        pose = pack['s2e'][i]
        raw = summarize(*samples(rec,pose.numpy()))
        validate_nearest(raw[0],pack['lidar_d'][i].numpy())
        points = b.make_frustum_ego(pose,pack['K'][i],'cpu')
        with np.load(rec['gt_path']) as gt:
            labels = torch.from_numpy(gt['semantics'])
            masks = torch.from_numpy(gt['mask_camera'].astype(bool))
        hits = [t.numpy() for t in b.surface.quadrant_hits(points,labels,masks,b.GRID_CFG)]
        add(totals,rec['scene'],hits,raw)
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(('scene','group','subset','method','total','n','mean_offset_m','mae_m',
                         'nearer_pct','farther_pct','within_1m_pct','within_025m_pct'))
        for key,val in sorted(totals.items()):
            if val[1]:
                writer.writerow([*key,int(val[0]),int(val[1]),*(val[2:4]/val[1]),*(100*val[4:]/val[1])])
    print(len(ids),'frames verified',out)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v112_observations.csv'))
    run(cli.parse_args().out)
