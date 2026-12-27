"""Geometry-only temporal support. All labels and object poses are audit-only evidence."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from tools.eval import coverage_v199 as base, metric_v199 as metric

cov, reg, grid = base.cov, base.reg, base.g
require = reg.require
SHAPE = cov.SHAPE
SIZE = int(np.prod(SHAPE))
STATIC = (11, 12, 13, 14, 15, 16)
DYNAMIC = cov.DYNAMIC
MODES = (*base.EXPERIMENT, 'metric', 'horizon_minus', 'horizon_plus', 'bottom_minus', 'bottom_plus')
PAIRS = dict(stagger_horizon=('horizon_minus', 'horizon_plus'),
             stagger_bottom=('bottom_minus', 'bottom_plus'),
             horizon_band=('horizon', 'band'), metric_bottom=('metric', 'bottom'))
EVIDENCE = ('surface', 'joint', 'lidar')
MOTION = ('index', 'ego', 'rigid')
GROUPS = ('all', 'static', 'road', 'manmade', 'dyn8', 'pedestrian', 'cycle', 'car', 'bus_truck',
          'moving', 'moving_pedestrian', 'moving_instances', 'moving_ped_instances')


def stagger(bounds, shift):
    """Keep both FOV edges. Interior edges move by one eighth of a nominal row."""
    require(bounds.shape == (6, 17) and np.all(np.diff(bounds) > 0) and shift in (-.125, .125),
            'Expected one of the two complementary phases')
    result = bounds.copy()
    side = np.diff(bounds, axis=1)
    result[:, 1:-1] += shift*(side[:, 1:] if shift > 0 else side[:, :-1])
    return result


def layout(ds, t, raw, mode):
    if mode in base.EXPERIMENT:
        return base.geometry(ds, t, raw, mode)
    k, rt = raw['K'], ds._s2e[t]
    if mode == 'metric':
        bounds = metric.edges(k, rt)
    else:
        require(mode in MODES, 'Unknown grid')
        key, phase = mode.split('_')
        bounds = stagger(grid.edges(k, rt, key), -.125 if phase == 'minus' else .125)
    return bounds, grid.ray_inputs(k, rt, bounds)


def indices(xyz):
    cell = np.floor((xyz-cov.ORIGIN)/.4).astype(np.int64)
    good = ((cell >= 0) & (cell < SHAPE)).all(-1)
    ids = np.full(len(cell), -1, np.int32)
    ids[good] = np.ravel_multi_index(tuple(cell[good].T), SHAPE)
    return ids


def returns(points, s2e, k, boundaries):
    """Keep actual nearest LiDAR point identity per occupied camera cell."""
    depth = np.zeros(6*704, dtype=np.float64)
    ids = np.full(len(depth), -1, np.int32)
    for j, (T, K, edges) in enumerate(zip(s2e, k, boundaries)):
        xyz = reg.transform(np.linalg.inv(T), points)
        use = np.flatnonzero((xyz[:, 2] >= 1.) & (xyz[:, 2] < 45.))
        uvz = xyz[use] @ K.T
        x, y = (uvz[:, :2]/uvz[:, 2:]+.5).T
        col = np.floor(x*44/1600).astype(np.int32)
        row = np.searchsorted(edges, y, side='right')-1
        keep = (col >= 0) & (col < 44) & (row >= 0) & (row < 16)
        cell = (row[keep]*44+col[keep])+704*j
        z = uvz[keep, 2]
        order = np.argsort(z, kind='stable')
        loc, first = np.unique(cell[order], return_index=True)
        winners = order[first]
        ids[loc] = use[keep][winners]
        depth[loc] = z[winners]
    return depth, np.unique(ids[ids >= 0])


def evidence(pts, bounds, gt, mask, r, cloud, valid_return):
    d, c, _, ids, _ = base.hits(pts, gt, mask)
    depth, point_ids = returns(cloud, r['s2e'], r['K'], bounds)
    live = c >= 0
    fit = (np.abs(d-reg.bins(depth)) <= 1) & (depth > 0)
    require(len(ids) == int(live.sum()), 'Quadrant ID mismatch')
    joint = np.unique(ids[fit[live]])
    lidar = valid_return[point_ids]
    rows = dict(surface=np.unique(ids), joint=joint, lidar=np.unique(lidar[lidar >= 0]))
    return rows, dict(compatible=int((live & fit).any(0).sum()), lidar=int((depth > 0).sum()))


@dataclass(frozen=True)
class Box:
    category: int
    pose: np.ndarray
    half: np.ndarray


class Tracks:
    def __init__(self, raw):
        categories = reg.by_id(raw.meta/'category.json')
        records = reg.by_id(raw.meta/'instance.json')
        keys, self.boxes = {}, defaultdict(dict)
        for row in reg.by_id(raw.meta/'sample_annotation.json').values():
            token, track = row['sample_token'], row['instance_token']
            if token not in raw.keys:
                continue
            kind = cov.MAP.get(categories[records[track]['category_token']]['name'])
            if kind is None:
                continue
            j = keys.setdefault(track, len(keys))
            require(j not in self.boxes[token], 'Duplicate instance in one frame')
            self.boxes[token][j] = Box(kind, reg.pose(row), np.array(row['size'])[[1, 0, 2]]*.5)


def owners(active, label, world, boxes):
    """Strict matching. Do not inflate cuboids or assign ambiguous/overlapping support."""
    owner = np.full(SIZE, -1, dtype=np.int32)
    for c in DYNAMIC:
        rows = active[label[active] == c]
        if not len(rows):
            continue
        xyz = reg.transform(world, cov.centres(rows))
        for j, box in boxes.items():
            if box.category != c:
                continue
            local = (xyz-box.pose[:3, 3]) @ box.pose[:3, :3]
            valid = rows[(np.abs(local) <= box.half).all(1)]
            owner[valid] = np.where(owner[valid] == -1, j, -2)
    return owner


@dataclass
class Frame:
    token: str
    prev: str
    clock: int
    scene: str
    world: np.ndarray
    label: np.ndarray
    owner: np.ndarray
    boxes: dict
    hits: dict
    controls: dict


def make_frame(ds, raw, tracks, t):
    row = ds.infos[t]
    token = row['token']
    r = raw.frame(token)
    cloud = reg.lidar(r)
    gt, mask = ds._target(t)
    label = np.where(mask & (gt < 17), gt, 255).ravel()
    valid_ids = np.flatnonzero(label < 17)
    owner = owners(valid_ids, label, r['world'][6], tracks.boxes[token])
    lidar_voxels = indices(cloud)
    lidar_voxels[(lidar_voxels >= 0) & (label[lidar_voxels] == 255)] = -1
    hits, controls = {}, {}
    torch_gt, torch_mask = torch.from_numpy(gt), torch.from_numpy(mask)
    for tag in MODES:
        bounds, spec = layout(ds, t, r, tag)
        hits[tag], controls[tag] = evidence(spec, bounds, torch_gt, torch_mask, r, cloud, lidar_voxels)
    return Frame(token, row['prev'], int(r['time'][6]), row['scene_name'], r['world'][6], label, owner,
                 tracks.boxes[token], hits, controls)


def rigid_map(old_ego, new_ego, old_box, new_box):
    """Old ego -> world -> object-local -> new world -> new ego."""
    require(old_box.category == new_box.category, 'Changed class on object track')
    return np.linalg.inv(new_ego) @ new_box.pose @ np.linalg.inv(old_box.pose) @ old_ego


def transport(old, now):
    require(old.token == now.prev and old.scene == now.scene, 'Nonadjacent or cross-scene input')
    dt = (now.clock-old.clock)/1.e6
    require(.2 <= dt <= .8, 'Unexpected frame spacing')
    paired = old.boxes.keys() & now.boxes.keys()
    changed = [j for j in paired if np.linalg.norm(
        now.boxes[j].pose[:2, 3]-old.boxes[j].pose[:2, 3])/dt >= 1.]
    current_moving = np.isin(now.owner, changed)
    static = np.isin(old.label, STATIC)
    tracked = np.isin(old.owner, list(paired))
    ids = np.flatnonzero(static | tracked)
    labels, owners_before = old.label[ids], old.owner[ids]
    xyz = cov.centres(ids)
    warp = np.linalg.inv(now.world) @ old.world
    ego = reg.transform(warp, xyz)
    true = ego.copy()
    for j in paired:
        where = owners_before == j
        if where.any():
            pose = rigid_map(old.world, now.world, old.boxes[j], now.boxes[j])
            true[where] = reg.transform(pose, xyz[where])
    expected = indices(true)
    accepted, checks = {}, {}
    for mode, proposed in (('index', ids), ('ego', indices(ego)), ('rigid', expected)):
        # Use the same source set and exact target class/track gate in every
        # control. Even agreement on class and ID cannot prove same voxel.
        ok = ((proposed >= 0) & (now.label[proposed] == labels) &
              (static[ids] | (now.owner[proposed] == owners_before)))
        gridmap = np.full(SIZE, -1, np.int32)
        gridmap[ids[ok]] = proposed[ok]
        accepted[mode] = gridmap
        for kind, selected in (('static', static[ids]), ('dyn8', tracked[ids]),
                               ('moving', np.isin(owners_before, changed))):
            checks[mode, kind] = dict(source=int(selected.sum()), accepted=int((ok & selected).sum()),
                wrong_voxel=int((selected & ok & (expected != proposed)).sum()))
    return accepted, current_moving, checks, float(np.linalg.norm(warp[:2, 3]))
