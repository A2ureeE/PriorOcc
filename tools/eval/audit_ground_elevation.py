"""Compare raw laser heights with the labels stored in their XY columns.

The scan has no semantic annotation here. Restrict to columns containing
only one non-free class in the occupancy file and at least one camera-visible
voxel of that class. This selects a subset, not a lidar semantic benchmark.
Compute distance to the closest occupied voxel centre, coverage after raising
the proxy, and horizontal controls; keep GT and camera coordinates unchanged.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_depth_observations import source,b


def raw_xyz(rec):
    points = np.fromfile(rec['lidar_path'],np.float32).reshape(-1,5)[:,:3]
    return points@rec['lidar_s2e'][:3,:3].T+rec['lidar_s2e'][:3,3]


def locations(xyz,gt,visible):
    if gt.shape!=(200,200,16) or visible.shape!=gt.shape or xyz.shape[1]!=3:
        raise ValueError('Expected the standard occupancy grid')
    ij = np.floor((xyz[:,:2]+40.)/.4).astype(int)
    r = np.linalg.norm(xyz[:,:2],axis=-1)
    use = (r>=4)&(r<35)&(xyz[:,2]>=-1.)&(xyz[:,2]<5.4)&(ij>=1).all(1)&(ij<199).all(1)
    ij,z = ij[use], xyz[use,2]
    x,y = ij.T
    cells = gt[x,y]
    occupied = (cells<17)
    klass = cells.min(1)
    match = cells==klass[:,None]
    pure = (klass<17) & (match|(~occupied)).all(1) & (match&visible[x,y]).any(1)
    x,y,z,klass = (v[pure] for v in (x,y,z,klass))
    assigned = match[pure]
    centres = np.arange(16)*.4-.8
    distances = np.where(assigned,np.abs(centres[None,:]-z[:,None]),np.inf)
    residual = z-centres[distances.argmin(1)]
    iz = np.floor((z+1.)/.4).astype(int)
    matches = []
    for dx,dy,raise_by in ((0,0,-1),(0,0,0),(0,0,1),(0,0,2),(0,0,3),
                           (-1,0,0),(1,0,0),(0,-1,0),(0,1,0)):
        # Testing a label higher by h queries the source at a lower index.
        j = iz-raise_by
        matches.append((j>=0)&(j<16)&(gt[x+dx,y+dy,j.clip(0,15)]==klass))
    return klass,residual,z,np.stack(matches,1)


def aggregate(rows):
    n = sum(len(v) for v,_,_ in rows)
    residual = np.concatenate([r for r,_,_ in rows])
    height = np.concatenate([z for _,z,_ in rows])
    votes = sum(v for _,_,v in rows)
    return [n,*np.percentile(residual,[10,25,50,75,90]),float(np.median(height)),*(votes*100/n)]


def run(out):
    if out.exists():
        raise FileExistsError(out)
    records = source.build_index()
    ids, _ = b.scene_split([r['scene'] for r in records],5)
    totals = defaultdict(list)
    for i in ids:
        rec = records[i]
        with np.load(rec['gt_path']) as f:
            gt,visible = f['semantics'],f['mask_camera'].astype(bool)
        c,err,height,votes = locations(raw_xyz(rec),gt,visible)
        for k in np.unique(c):
            selected = c==k
            row = (err[selected].astype('f'),height[selected],votes[selected].sum(0))
            for scope in ('all',rec['scene']):
                totals[scope,k].append(row)
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['scene','class','n','p10_m','p25_m','p50_m','p75_m','p90_m','median_laser_z',
                         'lower1','original','raise1','raise2','raise3','left','right','back','forward'])
        for key,rows in sorted(totals.items()):
            writer.writerow([*key,*aggregate(rows)])
    print(out)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v112_elevation.csv'))
    run(cli.parse_args().out)
