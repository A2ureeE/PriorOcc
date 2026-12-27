"""Are adjacent channels supported by the same visible voxel? Test geometry against fixed phase."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import reference_audit_v212 as audit, sensor_pairs_v206 as sensor

g,reg,require = audit.g,audit.reg,audit.require


def measure(points, raw):
    """Retain the identity of the nearest point before checking semantic proxies or visibility."""
    depth = {k:np.zeros(g.RAYS) for k in ('cell','end')}
    ids = {k:np.full(g.RAYS,-1,dtype=np.int32) for k in depth}
    for j,(pose,k) in enumerate(zip(raw['s2e'],raw['K'])):
        xyz = reg.transform(np.linalg.inv(pose),points)
        used = np.flatnonzero((xyz[:,2] >= 1.) & (xyz[:,2] < 45.))
        pix = xyz[used] @ k.T
        u,v = (pix[:,:2]/pix[:,2:]+.5).T
        u,v = u*.44,v*.44-140.
        good = (u >= 0.) & (u < 704.) & (v >= 0.) & (v < 256.)
        u,v,z = u[good],v[good],pix[good,2]
        order = np.argsort(z,kind='stable')
        for name in depth:
            if name == 'end':
                x = np.clip(np.floor((u-.22)*43./703.+.5),0,43)
                y = np.clip(np.floor((v-.22)*15./255.+.5),0,15)
            else:
                x,y = np.floor(u/16.),np.floor(v/16.)
            slot = ((704*j)+(44*y+x)).astype(int)
            values,first = np.unique(slot[order],return_index=True)
            selected = order[first]
            depth[name][values] = z[selected]
            ids[name][values] = used[good][selected]
    return depth,ids


def permutation(left,eligible,stratum):
    """Expected probability of the earlier candidate after shuffling within fixed strata."""
    key = stratum[eligible]
    weights = np.zeros_like(left,dtype=np.float64)
    if key.size:
        _,index = np.unique(key,return_inverse=True)
        probability = np.bincount(index,weights=left[eligible])/np.bincount(index)
        weights[eligible] = probability[index]
    return weights


def neighboring(s, measured, tags, voxels):
    # Distance i always denotes the interval [1+.5*i, 1.5+.5*i).
    d = s.d
    m = reg.bins(measured)
    start = 1.+.5*d
    valid = (s.cls >= 0) & (m >= 0)
    left = (d > 0) & (s.entry < start-1.e-5)
    right = (d < 87) & (s.exit > start+.5+1.e-5)
    # Both possible neighboring labels must lie inside the output depth support.
    # Retain exactly one extra legal candidate so that all direction controls have equal budget.
    eligible = valid & (d > 0) & (d < 87) & (left ^ right)
    earlier = (m == d-1) & eligible
    later = (m == d+1) & eligible
    actual = (earlier & left) | (later & right)
    crossed = (earlier & right) | (later & left)
    require(np.array_equal(actual | crossed,earlier | later) and not (actual & crossed).any(),
            'Nonexclusive depth candidates')
    strat = (np.arange(len(d))//704*17+s.cls)*88+d
    p = permutation(left,eligible,strat)
    expected = earlier*p + later*(1.-p)
    predicted = sensor.coarse(s.cls)
    known = (tags >= 0) & valid
    matched = (tags == predicted) & known
    same_cell = valid & (s.voxel == voxels)
    split = np.where(left,p,1.-p)
    stats = dict(n=valid, singleton=eligible, left=eligible & left,
                 either=eligible & (earlier | later), exact=eligible & (m == d),
                 picked=actual, reversed=crossed, always_left=earlier, always_right=later,
                 permuted=expected, mixed=eligible & (split < 1.),
                 known=eligible & known, same_class=eligible & matched,
                 exact_same=eligible & (m == d) & matched,
                 picked_same=actual & matched, reversed_same=crossed & matched,
                 permuted_same=expected*matched, earlier_same=earlier & matched,
                 later_same=later & matched,
                 voxel=eligible & same_cell, exact_voxel=eligible & same_cell & (m == d),
                 picked_voxel=actual & same_cell, reversed_voxel=crossed & same_cell,
                 permuted_voxel=expected*same_cell,
                 earlier_voxel=earlier & same_cell, later_voxel=later & same_cell)
    groups = g.groups(s.cls)
    return {k:g.sums(groups[k],stats) for k in
            ('visible','dynamic','car','pedestrian','bus','truck','ground','manmade')}


@torch.inference_mode()
def run(root,reference,out):
    require(not out.exists(),'Expected a fresh directory')
    reg.windows.worker_init(0)
    ds,raw = audit.exact.train(root)
    ref = json.loads((reference/'summary.json').read_text())
    require(ref['train']==ds.identity and ref['sha256'][Path(g.__file__).name]==reg.digest(Path(g.__file__)),
            'Changed geometry or training sites')
    tables = defaultdict(Counter)
    boxes = sensor.annotations(raw)
    for i,token in enumerate(ds.tokens):
        r = raw.frame(token)
        gt,mask = ds.targets(i)
        points,radii = sensor.scan(r)
        tags,_ = sensor.proxies(points,radii,r['world'][-1],boxes[token])
        depth,ids = measure(points,r)
        expected = g.sensor_return(r,points)
        require(all(np.array_equal(depth[k],expected[k]) for k in depth),'Changed depth assignment')
        scene = ds.scenes[i]
        direct = sensor.geom.indices(points)
        public = sensor.geom.indices(reg.transform(np.linalg.inv(r['world'][0]) @ r['world'][-1],points))
        for item in g.grids(r):
            hit = g.first(item,g.flatten(item.xyz),gt,mask)
            key = 'end' if item.endpoint else 'cell'
            chosen = ids[key]
            voxels = public if item.mode=='public' else direct
            rows = neighboring(hit,depth[key],np.where(chosen >= 0,tags[chosen],-1),
                               np.where(chosen >= 0,voxels[chosen],-1))
            for group,row in rows.items():
                for split in (scene,ref['light'][scene],'total'):
                    tables[split,item.mode,group].update(row)
        if i in (0,99,205):
            print(i+1,tables['total','lidar','dynamic']['singleton'],flush=True)
    import csv
    matches = 0
    with (reference/'source.csv').open() as f:
        for record in csv.DictReader(f):
            key = tuple(record[t] for t in ('split','mode','group'))
            if key not in tables:
                continue
            require(tables[key]['n'] == int(record['matched_use']), 'Failed first-surface replay')
            matches += 1
    require(matches == len(tables) and len(ds)==ref['anchors'],'Missing first surface control')
    paths = (Path(__file__),Path(g.__file__),Path(sensor.__file__),Path(sensor.geom.__file__),
             reference/'source.csv',reference/'summary.json')
    metadata = dict(train=ds.identity,matches=matches,sha256={p.name:reg.digest(p) for p in paths})
    audit.save(out,dict(neighbors=tables),metadata)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('experiment_reports/v212_reference'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.reference,args.out)
