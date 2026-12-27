"""CPU-only training-label audit. Sensor proposals never consult occupancy or the held-out returns."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from tools.eval import temporal_grid_v203 as geom

reg, cov, base = geom.reg, geom.cov, geom.base
require = reg.require
UNKNOWN = -1
GROUND = 18  # A group, not the road class.
DYNAMIC = cov.DYNAMIC
CELLS = 6*16*44


def coarse(labels):
    """Collapse ground categories exclusively for scoring. Do not invent a fine class."""
    return np.where((labels >= 11) & (labels <= 14), GROUND, labels).astype(np.int16)


def annotations(raw):
    """Keep *all* annotated cuboids. Unmapped categories can veto a ground proxy."""
    categories = reg.by_id(raw.meta/'category.json')
    records = reg.by_id(raw.meta/'instance.json')
    boxes = defaultdict(list)
    for row in reg.by_id(raw.meta/'sample_annotation.json').values():
        if row['sample_token'] not in raw.keys:
            continue
        cat = records[row['instance_token']]['category_token']
        label = cov.MAP.get(categories[cat]['name'], UNKNOWN)
        boxes[row['sample_token']].append(geom.Box(label, reg.pose(row),
                                                  np.array(row['size'])[[1, 0, 2]]*.5))
    return boxes


def scan(r):
    """Verify the native ordering before interleaving entire beams or whole firing blocks."""
    pts = np.fromfile(r['paths'][-1], dtype='<f4').reshape(-1, 5)
    index = np.arange(len(pts))
    require(len(index) > 0 and len(index) % 32 == 0 and np.isfinite(pts).all() and
            np.array_equal(pts[:, 4], index % 32), 'Unknown ring layout')
    radius = np.linalg.norm(pts[:, :3], axis=1)
    angles = np.rad2deg(np.arctan2(pts[:, 2], np.linalg.norm(pts[:, :2], axis=1)))
    angles[radius < 1.] = np.nan
    require((np.diff(np.nanmedian(angles.reshape(-1, 32), axis=0)) > 0).all(),
            'Expected ordered measured beam elevation')
    return reg.transform(r['lidar_s2e'], pts[:, :3]), radius


def proxies(ego, radius, world, boxes):
    """Strict isolated instances. Exclude the bottom 20 cm and all ambiguous cuboids."""
    pos = reg.transform(world, ego)
    count = np.zeros(len(pos), np.int32)
    cls = np.full(len(pos), UNKNOWN, np.int16)
    for box in boxes:
        centre, rotation = box.pose[:3, 3], box.pose[:3, :3]
        bounds = np.abs(rotation) @ box.half
        cand = np.flatnonzero((np.abs(pos[:, 0]-centre[0]) <= bounds[0]+1.e-8) &
                              (np.abs(pos[:, 1]-centre[1]) <= bounds[1]+1.e-8))
        local = (pos[cand]-centre) @ rotation
        inside = (np.abs(local) <= box.half).all(1)
        count[cand[inside]] += 1
        if box.category in DYNAMIC:
            safe = inside & (local[:, 2]+box.half[2] >= .20)
            cls[cand[safe]] = box.category
    cls[count != 1] = UNKNOWN
    cls[(count == 0) & (np.abs(ego[:, 2]) <= .20)] = GROUND
    cls[radius < 2.] = UNKNOWN
    return cls, count


@dataclass(frozen=True)
class Slots:
    """Four quadrants by cells. A missing class does not invalidate a measured depth."""
    cls: np.ndarray
    d: np.ndarray

    @property
    def known(self):
        return self.cls >= 0


@dataclass(frozen=True)
class Observed(Slots):
    z: np.ndarray
    pid: np.ndarray

    def nearest(self):
        nearest = np.min(np.where(self.d < 0, 99, self.d), axis=0)
        return np.where(nearest > 87, -1, nearest)


def projected(points, r, bounds):
    """Pixel-edge convention. Keep the complete scan before splitting or checking semantics."""
    rows = []
    for j, (T, K, edges) in enumerate(zip(r['s2e'], r['K'], bounds)):
        xyz = reg.transform(np.linalg.inv(T), points)
        use = np.flatnonzero((xyz[:, 2] >= 1.) & (xyz[:, 2] < 45.))
        p = xyz[use] @ K.T
        x, y = (p[:, :2]/p[:, 2:]+.5).T
        u = x*44/1600
        col = np.floor(u).astype(np.int32)
        row = np.searchsorted(edges, y, side='right')-1
        keep = (col >= 0) & (col < 44) & (row >= 0) & (row < 16)
        a, b = row[keep], col[keep]
        frac_y = (y[keep]-edges[a])/(edges[a+1]-edges[a])
        q = (u[keep]-b >= .5)*2 + (frac_y >= .5)
        index = (j*16+a)*44+b+q*CELLS
        rows.append((index, use[keep], p[keep, 2]))
    loc, pid, z = (np.concatenate(arrays) for arrays in zip(*rows))
    order = np.argsort(z, kind='stable')
    return loc[order], pid[order], z[order]


def nearest(proj, cls, split=None):
    """Apply Z-buffer *before* masking unknown classes. Never look behind an unknown return."""
    loc, pid, z = proj
    if split is not None:
        keep = split[pid]
        loc, pid, z = loc[keep], pid[keep], z[keep]
    qid, first = np.unique(loc, return_index=True)
    ids = np.full((4, CELLS), -1, np.int32)
    depth = np.zeros((4, CELLS), np.float64)
    ids.ravel()[qid] = pid[first]
    depth.ravel()[qid] = z[first]
    tags = np.where(ids < 0, UNKNOWN, cls[ids])
    return Observed(tags, reg.bins(depth), depth, ids)


def real_rays(source, points, r, gt, visible):
    """Recast occupancy along the exact subpixel direction of each winning LiDAR return."""
    q, i = np.nonzero(source.d >= 0)
    origin = r['s2e'][i//704, :3, 3]
    delta = (points[source.pid[q, i]]-origin)/source.z[q, i, None]
    depths = 1.25+.5*np.arange(88)
    ix = 0
    valid = np.ones((len(i), len(depths)), dtype=bool)
    for axis, size in enumerate(cov.SHAPE):
        xyz = origin[:, axis, None] + delta[:, axis, None]*depths
        loc = np.floor((xyz-cov.ORIGIN[axis])/.4).astype(np.int32)
        valid &= (loc >= 0) & (loc < size)
        ix = ix*size+loc.clip(0, size-1)
    occupied = valid & (gt.ravel()[ix] != 17)
    k = occupied.argmax(1)
    first = ix[np.arange(len(i)), k]
    has = occupied.any(1)
    good = has & visible.ravel()[first] & (gt.ravel()[first] < 17)
    cls = np.full_like(source.cls, UNKNOWN)
    d = np.full_like(source.d, -1)
    blocked = np.zeros_like(cls, bool)
    cls[q[good], i[good]] = coarse(gt.ravel()[first[good]])
    d[q[good], i[good]] = k[good]
    blocked[q, i] = has & ~good
    return Slots(cls, d), blocked


def strata(s):
    """Define selection solely from the source. No hold-out or occupancy statistic enters."""
    ok = s.known
    mixed = ok.any(0) & (s.cls.max(0) != np.where(ok, s.cls, 99).min(0))
    different = np.zeros_like(mixed)
    for a, b in zip(*np.triu_indices(4, 1)):
        different |= (ok[a] & ok[b] & (s.cls[a] != s.cls[b]) &
                      (np.abs(s.d[a]-s.d[b]) >= 3))
    ground = (s.cls == GROUND).any(0)
    ped = (s.cls == 7).any(0)
    return dict(known=ok.any(0), pure=ok.any(0) & ~mixed, mixed=mixed, separated=different,
                boundary=ground & mixed, gap_boundary=ground & different, gap_objects=~ground & different,
                gap_ped=ped & different)


def pair_mass(src, qclass, qdepth, columns):
    """Uniform per-source mass. All nonidentity pairings are averaged via off-diagonal pairs.

    The crossed law draws distinct source indices uniformly, so it preserves *both* marginals.
    Sparse sets of size one retain their original pairing.
    """
    live = src.known[:, columns]
    n = live.sum(0)
    a = live & (src.cls[:, columns] == qclass)
    b = live & (np.abs(src.d[:, columns]-qdepth) <= 1)
    same = (a & b).sum(0)
    norm = n.clip(1)
    product = a.sum(0)*b.sum(0)
    return dict(paired=same/norm, marginal=product/norm**2,
                crossed=np.where(n <= 1, same, (product-same)/(norm*(norm-1)).clip(1)),
                class_mass=a.sum(0)/norm, depth_mass=b.sum(0)/norm, any_joint=(same > 0))


def scores(src, test, occ=None):
    """Per-query support, on a common sensor-selected denominator for every comparison."""
    q, i = np.nonzero(test.known & src.known.any(0))
    cls, d = test.cls[q, i], test.d[q, i]
    m = pair_mass(src, cls, d, i)
    single = np.abs(src.nearest()[i]-d) <= 1
    m['single_depth'] = single
    m['same_classes_single_depth'] = m['class_mass']*single
    if occ is not None:
        o = pair_mass(occ, cls, d, i)
        m.update(occ_paired=o['paired'], occ_marginal=o['marginal'], occ_class=o['class_mass'],
                 occ_any=o['any_joint'], occ_classes_single_depth=o['class_mass']*single)
    return i, cls, m


def order(src, test):
    """One class-distinct, non-overlapping depth pair per cell, selected without the test set."""
    a, b = np.triu_indices(4, 1)
    gap = np.abs(src.d[a]-src.d[b])
    eligible = src.known[a] & src.known[b] & (src.cls[a] != src.cls[b]) & (gap >= 3)
    i = np.flatnonzero(eligible.any(0))
    k = np.where(eligible[:, i], gap[:, i], -1).argmax(0)
    a, b = a[k], b[k]
    direct = src.d[a, i] < src.d[b, i]
    near, far = np.where(direct, a, b), np.where(direct, b, a)
    ca, cb = src.cls[near, i], src.cls[far, i]
    da, db = src.d[near, i], src.d[far, i]
    y, z = test.cls[:, i], test.d[:, i]
    u, v = y == ca, y == cb
    both = u.any(0) & v.any(0)
    right = both & (np.where(u, z, -1).max(0) < np.where(v, z, 99).min(0))
    wrong = both & (np.where(u, z, 99).min(0) > np.where(v, z, -1).max(0))
    exact = (u & (np.abs(z-da) <= 1)).any(0) & (v & (np.abs(z-db) <= 1)).any(0)
    cross = (u & (np.abs(z-db) <= 1)).any(0) & (v & (np.abs(z-da) <= 1)).any(0)
    g = (ca == GROUND) | (cb == GROUND)
    p = (ca == 7) | (cb == 7)
    groups = dict(all=np.ones_like(g), boundary=g, objects=~g, pedestrian=p,
                  ground_near=ca == GROUND, ground_far=cb == GROUND,
                  near_15=da < 28, far_15=da >= 28)
    rows = dict(near_present=u.any(0), far_present=v.any(0), both=both, correct=right,
                reversed=wrong, ambiguous=both & ~(right | wrong),
                exact_both=exact, exact_crossed=cross)
    return i, groups, rows
