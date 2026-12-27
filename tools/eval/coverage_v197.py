"""Model-independent geometric support on the six mini training scenes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import registration_v197 as reg, priorocc_surface_pairs as surface

GRID = dict(x=(-40., 40., .4), y=(-40., 40., .4), z=(-1., 5.4, .4))
SHAPE = (200, 200, 16)
ORIGIN = np.array([-40., -40., -1.])
DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
GROUPS = dict(all=tuple(range(17)), dyn8=DYNAMIC, pedestrian=(7,), cycle=(2, 6), car=(4,),
              bus_truck=(3, 10), road=(11,), manmade=(15,))
MAP = {'vehicle.bicycle': 2, 'vehicle.bus.bendy': 3, 'vehicle.bus.rigid': 3, 'vehicle.car': 4,
       'vehicle.construction': 5, 'vehicle.motorcycle': 6, 'vehicle.trailer': 9, 'vehicle.truck': 10,
       **{'human.pedestrian.'+tag: 7 for tag in ('adult', 'child', 'construction_worker', 'police_officer')}}
POLICIES = ('full', 'center', 'bottom')
require = reg.require


def camera_grid(k, mode):
    require(mode in POLICIES, 'Expected a fixed RGB area')
    if mode == 'center':
        result = reg.intrinsics(k, 'bottom')
        result[:, 1, 2] += 70
        return result
    return reg.intrinsics(k, mode)


def centres(indices):
    return ORIGIN + (np.column_stack(np.unravel_index(indices, SHAPE))+.5)*.4


def in_image(points, extrinsics, k):
    """At least one camera containing this voxel centre in [1,45) camera Z."""
    result = np.zeros(len(points), dtype=bool)
    for pose, K in zip(extrinsics, k):
        xyz = reg.transform(np.linalg.inv(pose), points)
        xy = (xyz @ K.T)[:, :2]
        z = xyz[:, 2]
        result |= ((1 <= z) & (z < 45) & (xy[:, 0] >= -.5*z) & (xy[:, 0] < 703.5*z)
                   & (xy[:, 1] >= -.5*z) & (xy[:, 1] < 255.5*z))
    return result


class Moving:
    """Use only the previous annotated location for a speed proxy. Never read future boxes."""
    def __init__(self, raw):
        self.samples = raw.samples
        cats = reg.by_id(raw.meta/'category.json')
        inst = reg.by_id(raw.meta/'instance.json')
        names = {k: cats[v['category_token']]['name'] for k, v in inst.items()}
        ann = reg.by_id(raw.meta/'sample_annotation.json')
        self.boxes = defaultdict(list)
        for row in ann.values():
            token = row['sample_token']
            c = MAP.get(names[row['instance_token']])
            if token not in raw.keys or c is None or not row['prev']:
                continue
            previous = ann[row['prev']]
            if previous['sample_token'] != self.samples[token]['prev']:
                continue
            require(previous['instance_token'] == row['instance_token'], 'Changed object track')
            dt = (self.samples[token]['timestamp']-self.samples[previous['sample_token']]['timestamp'])*1.e-6
            require(.2 <= dt <= .8, 'Motion must use one prior keyframe')
            delta = np.subtract(row['translation'], previous['translation'])
            if np.linalg.norm(delta[:2])/dt >= 1.:
                self.boxes[token].append((c, reg.pose(row), np.array(row['size'])[[1, 0, 2]]))

    def owners(self, token, world, ids, xyz, labels):
        """Match visible same-class voxels within half a voxel of a moving box."""
        owner = np.full(np.prod(SHAPE), -1, np.int32)
        boxes = self.boxes[token]
        by_class = {c: np.flatnonzero(labels == c) for c in DYNAMIC}
        global_xyz = reg.transform(world, xyz)
        cost = np.full(len(ids), np.inf)
        for j, (c, pose, size) in enumerate(boxes):
            positions = by_class[c]
            offset = (global_xyz[positions]-pose[:3, 3]) @ pose[:3, :3]
            normalized = np.abs(offset)/(size*.5+.2)
            distance = normalized.max(axis=1)
            match = (distance <= 1) & (distance < cost[positions])
            chosen = positions[match]
            owner[ids[chosen]] = j
            cost[chosen] = distance[match]
        return owner, np.array([c for c, _, _ in boxes], dtype=np.int32)


def first_surfaces(points, gt, mask):
    """Recover exact voxel IDs of supervised quadrant hits, including occlusion rejection."""
    depth, label = surface.quadrant_hits(points, gt, mask, GRID)
    pairs = surface.hit_pairs(depth, label)
    centre_d, centre_c = surface.first_hit(points, gt, mask, GRID)
    valid = label >= 0
    q, flat = valid.nonzero(as_tuple=True)
    cam = flat // (16*44)
    row, col = flat//44 % 16, flat % 44
    d = depth[q, flat]
    top = points[cam, d, 0, 0]
    dx = (points[cam, d, 0, 1]-top)*.25
    dy = (points[cam, d, 1, 0]-top)*.25
    offset = torch.stack((-dx-dy, -dx+dy, dx-dy, dx+dy))
    xyz = points[cam, d, row, col] + offset[q, torch.arange(len(q))]
    ijk = torch.floor((xyz-xyz.new_tensor(ORIGIN))/.4).long()
    ids = (ijk[:, 0]*200+ijk[:, 1])*16+ijk[:, 2]
    require(torch.equal(gt.flatten()[ids].long(), label[valid]) and mask.flatten()[ids].all(),
            'Quadrant hit ID reconstruction disagrees with actual targets')
    return (depth.numpy(), label.numpy(), pairs.numpy(), ids.numpy(), centre_c.numpy(), centre_d.numpy())


def objects(owner, ids, boxes, group):
    active = np.unique(owner[ids])
    active = active[active >= 0]
    return set(active[np.isin(boxes[active], group)].tolist())


def tally(gt, visible, raw, grid, points, lidar_ego, context):
    ids, xyz, labels, owner, boxes = context
    projected = in_image(xyz, raw['s2e'], grid)
    d, c, pairs, first_ids, main, _ = first_surfaces(points, torch.from_numpy(gt), torch.from_numpy(visible))
    zbuf = reg.nearest_depth(lidar_ego, raw['s2e'], grid).ravel()
    supported = np.unique(first_ids)
    hit = np.isin(ids, supported)
    valid = (c >= 0)
    depth_valid = zbuf > 0
    fit = valid & (np.abs(d-reg.bins(zbuf)) <= 1) & depth_valid
    ray = dict(rays=main.size, first_valid=int((main >= 0).sum()), valid_cells=int(valid.any(0).sum()),
               lidar=int(depth_valid.sum()), has_both=int((valid.any(0) & depth_valid).sum()),
               no_anchor=int((~valid.any(0) & ~depth_valid).sum()), pair_count=len(pairs),
               compatible=int(fit.any(0).sum()), valid_quadrants=int(valid.sum()))
    categories = {}
    for name, group in GROUPS.items():
        m = np.isin(labels, group)
        q = np.isin(c, group)
        categories[name] = dict(visible=int(m.sum()), in_frame=int((m & projected).sum()),
                first_covered=int((m & hit).sum()), main_hits=int(np.isin(main, group).sum()),
                quadrant_hits=int(q.sum()), effective_cells=int(q.any(0).sum()),
                compatible_cells=int((fit & q).any(0).sum()),
                pairs=int(np.isin(pairs[:, 3:], group).any(1).sum()))
    moving = {}
    for name in ('dyn8', 'pedestrian', 'cycle', 'car', 'bus_truck'):
        group = GROUPS[name]
        moving[name] = dict(boxes=int(np.isin(boxes, group).sum()),
                visible=objects(owner, ids, boxes, group),
                in_frame=objects(owner, ids[projected], boxes, group),
                first_covered=objects(owner, supported, boxes, group))
    return ray, categories, moving



def write_rows(path, rows):
    with path.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def movement(rows, reference):
    return dict(boxes=rows['boxes'], visible=len(rows['visible']), projected=len(rows['in_frame']),
                first_covered=len(rows['first_covered']),
                gained=len(rows['first_covered']-reference['first_covered']),
                lost=len(reference['first_covered']-rows['first_covered']))


def run(root, out):
    require(not out.exists(), 'Expected a new report directory')
    reg.windows.worker_init(0)
    ds, _ = reg.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    raw = reg.Raw(root, ds)
    moving = Moving(raw)
    frames, classes, boxes = [], defaultdict(Counter), defaultdict(Counter)
    totals = {k: Counter() for k in POLICIES}
    for i, t in enumerate(ds.indices):
        token = ds.tokens[i]
        r, (gt, visible) = raw.frame(token), ds.targets(i)
        scan = reg.lidar(r)
        ids = np.flatnonzero(visible & (gt < 17))
        xyz, labels = centres(ids), gt.ravel()[ids]
        owner, kinds = moving.owners(token, r['world'][6], ids, xyz, labels)
        context = ids, xyz, labels, owner, kinds
        reference = None
        for mode in POLICIES:
            grid = camera_grid(r['K'], mode)
            # Match the student's full-grid rounding, then offset the crop.
            scaled = ds._k[t].copy()
            if mode != 'full':
                scaled[:, 1] *= 396/256
                scaled[:, 1, 2] += .5*(396/256-1)-(70 if mode == 'center' else 140)
            require(np.max(np.abs(grid-scaled)) < .0002, 'Wrong pixel-to-ray mapping')
            pts = reg.windows.adapter['frustum'](torch.from_numpy(ds._s2e[t])[None],
                                                torch.from_numpy(scaled)[None], 'cpu')
            ray, cats, instances = tally(gt, visible, r, grid, pts, scan, context)
            require(cats['all']['quadrant_hits'] == ray['valid_quadrants'] and
                    cats['all']['effective_cells'] == ray['valid_cells'] and
                    cats['all']['pairs'] == ray['pair_count'], 'Ray count mismatch')
            if mode == 'full':
                reference = instances
            totals[mode].update(ray)
            frames.append(dict(scene=ds.scenes[i], token=token, mode=mode, **ray))
            for scene in (ds.scenes[i], 'total'):
                for name, row in cats.items():
                    classes[scene, mode, name].update(row)
                for name, row in instances.items():
                    boxes[scene, mode, name].update(movement(row, reference[name]))
        if i % 40 == 0:
            print('Compared raster support', i+1, len(ds), ds.scenes[i], flush=True)

    def summary(records):
        return [dict(scene=s, mode=m, group=g, **row) for (s, m, g), row in sorted(records.items())]

    for (scene, mode, name), row in boxes.items():
        baseline = boxes[scene, 'full', name]
        require(row['first_covered']-baseline['first_covered'] == row['gained']-row['lost'] and
                row['visible'] == baseline['visible'], 'Inconsistent moving-object support')
    report = dict(train=ds.identity, anchors=len(ds.indices), scenes=ds.ordered_scenes, totals=totals,
                  speed_cutoff_m_s=1., box_pad_m=.2, sha256=reg.digest(Path(__file__)),
                  registration_sha256=reg.digest(Path(reg.__file__)),
                  targets_sha256=reg.digest(Path(surface.__file__)),
                  annotation_sha256=reg.digest(raw.meta/'sample_annotation.json'))
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out/'frames.csv', frames)
    write_rows(out/'classes.csv', summary(classes))
    write_rows(out/'moving.csv', summary(boxes))
    (out/'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out)
