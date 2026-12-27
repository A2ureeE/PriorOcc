"""Frozen geometry audit. Coarse BEV pooling bounds never expand the 16-level semantic target."""
from dataclasses import dataclass

import numpy as np
import torch

from tools.eval import reference_v207 as ref

reg = ref.reg
require = reg.require
D = 88
RAYS = 6*16*44
GRID = np.array([200,200,16])
ORIGIN = np.array([-40.,-40.,-1.])
DYNAMIC = (2,3,4,5,6,7,9,10)
CATEGORIES = ('other','barrier','bicycle','bus','car','construction','motorcycle','pedestrian',
              'cone','trailer','truck','road','flat','sidewalk','terrain','manmade','vegetation')
MODES = ('public','aligned','lidar','end_mid','cell_edge','cell')


def flatten(values):
    return values.transpose(1,2).transpose(2,3).reshape(RAYS,D,*values.shape[4:])


@dataclass
class Geometry:
    mode: str
    xyz: torch.Tensor
    pose: torch.Tensor
    offset: float
    endpoint: bool


def grids(raw):
    """Keep the same depth predictor. Independently vary key time, image samples and depth samples."""
    old = ref.frustum(raw,'public','cpu')
    _, first = ref.calibration(raw,'public','cpu')
    k, lidar = ref.calibration(raw,'lidar','cpu')
    yield Geometry('public', old, first, 1.,True)
    # Transform the very same rays, including their FP32 pose quantization, into the label frame.
    delta = torch.from_numpy(np.linalg.inv(raw['world'][-1]) @ raw['world'][0]).float()
    aligned = old @ delta[:3,:3].T+delta[:3,3]
    yield Geometry('aligned',aligned,delta @ first,1.,True)
    yield Geometry('lidar',ref.frustum(raw,'lidar','cpu'),lidar,1.,True)
    d,v,u = torch.meshgrid(torch.arange(1.25,45.,.5),torch.linspace(0.,255.,16),
                           torch.linspace(0.,703.,44),indexing='ij')
    units = torch.stack([u*(1./.44)*d,(v+140.)*(1./.44)*d,d],-1)
    ray = lidar[:,:3,:3] @ torch.linalg.inv(k)
    xyz = units.view(1,-1,3) @ ray.transpose(1,2)+lidar[:,None,:3,3]
    yield Geometry('end_mid',xyz.reshape_as(old),lidar,1.25,True)
    K = torch.as_tensor(reg.intrinsics(raw['K'],'bottom'),dtype=torch.float32)
    d,v,u = torch.meshgrid(torch.arange(1.,45.,.5),torch.arange(16)*16.+7.5,
                           torch.arange(44)*16.+7.5,indexing='ij')
    units = torch.stack([u*d,v*d,d],-1)
    ray = lidar[:,:3,:3] @ torch.linalg.inv(K)
    xyz = units.view(1,-1,3) @ ray.transpose(1,2)+lidar[:,None,:3,3]
    yield Geometry('cell_edge',xyz.reshape_as(old),lidar,1.,False)
    yield Geometry('cell',ref.frustum(raw,'cell','cpu'),lidar,1.25,False)


def sensor_return(raw, cloud):
    """Compare a 16 px grid to nearest endpoint assignment, at identical physical raster support."""
    best = {name: np.full(RAYS, np.inf) for name in ('cell','end')}
    for j, (pose, k) in enumerate(zip(raw['s2e'], raw['K'])):
        xyz = reg.transform(np.linalg.inv(pose), cloud)
        u, v, z = (xyz[(xyz[:,2] >= 1.) & (xyz[:,2] < 45.)] @ k.T).T
        x = (u/z+.5)*.44
        y = (v/z+.5)*.44-140.
        keep = (x >= 0) & (x < 704) & (y >= 0) & (y < 256)
        x,y,z = x[keep],y[keep],z[keep]
        for name in best:
            if name == 'end':
                col = np.floor((x-.22)*43/703+.5).clip(0,43)
                row = np.floor((y-.22)*15/255+.5).clip(0,15)
            else:
                col = np.floor(x/16)
                row = np.floor(y/16)
            np.minimum.at(best[name], j*704+(row*44+col).astype(np.int32),z)
    return {name: np.where(np.isfinite(value),value,0.) for name,value in best.items()}


@dataclass
class Pool:
    strict: np.ndarray
    below: np.ndarray
    side: np.ndarray
    both: np.ndarray
    index: np.ndarray

    @property
    def truncate(self):
        return self.strict | self.below | self.side | self.both


def partition(xyz):
    """Apply the public one-slab quantizer on [ray,depth,3], preserving FP32 operation order."""
    coord = (xyz-xyz.new_tensor([-40.,-40.,-1.]))/xyz.new_tensor([.4,.4,6.4])
    x,y,z = coord.unbind(-1)
    new = coord.long()
    a,b,c = new.unbind(-1)
    keep = (a >= 0) & (a < 200) & (b >= 0) & (b < 200) & (c == 0)
    low = z < 0.
    side = (x < 0.) | (y < 0.)
    pieces = keep & ~low & ~side, keep & low & ~side, keep & ~low & side, keep & low & side
    return Pool(*(mask.numpy() for mask in pieces), (200*a+b).numpy())


@dataclass
class Surface:
    cls: np.ndarray
    d: np.ndarray
    voxel: np.ndarray
    entry: np.ndarray
    exit: np.ndarray


def interval(origin, direction, low, high):
    """Analytic slab intersection along a calibrated ray parameterized by camera Z."""
    parallel = np.abs(direction) < 1.e-12
    valid = ~parallel | ((low <= origin) & (origin < high))
    safe = np.where(parallel, 1., direction)
    a,b = (low-origin)/safe,(high-origin)/safe
    enter = np.where(parallel, -np.inf, np.minimum(a,b)).max(-1)
    leave = np.where(parallel, np.inf, np.maximum(a,b)).min(-1)
    return np.where(valid.all(-1),enter,np.inf), np.where(valid.all(-1),leave,-np.inf)


def first(g, points, gt, mask):
    """Floor into the 0.4 m target. A masked first occupied voxel blocks everything behind it."""
    idx = torch.floor((points-points.new_tensor(ORIGIN))/.4).long()
    a,b,c = idx.unbind(-1)
    ok = (a >= 0) & (a < 200) & (b >= 0) & (b < 200) & (c >= 0) & (c < 16)
    pos = ((a*200+b)*16+c).clamp(0,gt.size-1).numpy()
    occ = ok.numpy() & (gt.ravel()[pos] != 17)
    depth = occ.argmax(1)
    j = np.arange(len(depth))
    at = pos[j,depth]
    has = occ.any(1)
    visible = has & mask.ravel()[at] & (gt.ravel()[at] < 17)
    labels = np.where(visible,gt.ravel()[at].astype(np.int16),np.where(has,-2,-1))
    cells = np.column_stack(np.unravel_index(at,tuple(GRID)))
    origin = g.pose[:, :3, 3].numpy()[j//704].astype(np.float64)
    observed = g.offset+.5*depth
    direction = (points.numpy()[j,depth]-origin)/observed[:,None]
    low = ORIGIN+cells*.4
    entry, end = interval(origin,direction,low,low+.4)
    require(np.all(entry[visible] <= observed[visible]+2.e-3) and
            np.all(end[visible] >= observed[visible]-2.e-3), 'Unreproducible voxel intersection')
    return Surface(labels,depth,np.where(visible,at,-1),entry,end)


def groups(cls):
    result = {tag: cls == i for i,tag in enumerate(CATEGORIES)}
    result.update(all=np.ones_like(cls,bool), visible=cls >= 0, dynamic=np.isin(cls,DYNAMIC),
                  ground=(cls >= 11) & (cls <= 14), blocked=cls == -2, absent=cls == -1)
    return result


def destinations(gt, mask):
    """Exclusive classifications of receiving columns. Never infer a 3D label for an extra point."""
    labels = np.where(mask,gt,255).reshape(-1,16)
    visible = labels < 17
    ground = (labels >= 11) & (labels <= 14)
    moving = np.isin(labels,DYNAMIC).any(1)
    occupied = visible.any(1)
    flat = ground.any(1)
    flat_only = occupied & ~(visible & ~ground).any(1)
    rest = occupied & ~moving & ~flat_only
    return dict(all=np.ones(len(labels),bool), no_visible=~mask.reshape(-1,16).any(1),
                empty=~occupied & mask.reshape(-1,16).any(1), ground_only=flat_only,
                dynamic_clear=moving & ~flat, dynamic_ground=moving & flat, other=rest)


def sums(mask, values):
    return {name: float(v[mask].sum(dtype=np.float64)) if v.dtype.kind == 'f' else int(v[mask].sum())
            for name, v in values.items()}


def ray_values(g, points, pool, p, surface, measurements):
    """Each ray has one probability budget. Assign its off-grid tail to the source ray only."""
    n = len(p)
    depth = np.arange(D)[None]
    hit = surface.d[:,None]
    active = surface.cls >= 0
    right = active[:,None] & (depth == hit)
    near = active[:,None] & (np.abs(depth-hit) <= 1)
    low = pool.below | pool.both
    z = points.numpy()[:,:,2]
    paths = dict(strict=pool.strict, below=pool.below, side=pool.side, both=pool.both,
                 low_near=low & (z >= -1.4), low_mid=low & (z < -1.4) & (z >= -2.6),
                 low_deep=low & (z < -2.6), low_after=low & (depth > hit) & active[:,None],
                 low_before=low & (depth <= hit) & active[:,None],
                 exact=right, near=near)
    fields = {k: (p*m).sum(1,dtype=np.float64) for k,m in paths.items()}
    fields.update(n=np.ones(n,np.int32), samples_strict=pool.strict.sum(1),
                  samples_below=pool.below.sum(1), samples_side=pool.side.sum(1),
                  samples_both=pool.both.sum(1), has_below=low.any(1),
                  peak_below=low[np.arange(n),p.argmax(1)],
                  peak_close=active & (np.abs(p.argmax(1)-surface.d) <= 1))
    # Treat depth channel i as the physical interval [1+.5i,1.5+.5i).
    # For endpoint mode the sampled point lies on its lower edge.
    start = 1.+.5*surface.d
    left = surface.entry < start-1.e-5
    right = surface.exit > start+.5+1.e-5
    fields.update(prev_overlap=active & (surface.d > 0) & left,
                  next_overlap=active & (surface.d < 87) & right)
    for name in ('fixed','matched'):
        policy = 'end' if g.endpoint and name == 'matched' else 'cell'
        measured = measurements[policy]
        m = reg.bins(measured)
        valid = active & (measured > 0)
        lo = 1.+.5*m
        intersects = np.minimum(lo+.5,surface.exit)-np.maximum(lo,surface.entry) > 1.e-5
        result = dict(use=valid, same=valid & (m == surface.d),
                      close=valid & (np.abs(m-surface.d) <= 1),
                      interval=valid & intersects,
                      extra_left=valid & intersects & (m < surface.d),
                      extra_right=valid & intersects & (m > surface.d),
                      in_slab=valid & (measured >= surface.entry) & (measured < surface.exit))
        fields.update({name+'_'+k:v for k,v in result.items()})
    output = {}
    for label, mask in groups(surface.cls).items():
        row = sums(mask, fields)
        row['unique'] = int(np.unique(surface.voxel[mask & active]).size)
        output[label] = row
    return output


def columns(pool, p, columns):
    def mass(mask):
        return np.bincount(pool.index[mask],weights=p[mask],minlength=40000)
    normal = mass(pool.strict)
    below = mass(pool.below | pool.both)
    side = mass(pool.side)
    tall = normal+below+side
    values = dict(n=np.ones_like(normal,dtype=int), has_mass=tall > 0., extra=below > 0.,
                  new=(normal == 0.) & (below > 0.), dominant=below > normal+side,
                  strict=normal, low=below, xy=side, total=tall)
    result = {name: sums(mask, values) for name,mask in columns.items()}
    require(sum(row['n'] for k,row in result.items() if k != 'all') == 40000, 'Overlapping destination groups')
    return result


def feature_norm(g, pool, probs, feat, query):
    """Compute exact reference BEV aggregates and reconstruct independent lower-tail contributions."""
    strict = ref.pool(g.xyz,probs,feat,truncate=False)
    native = ref.pool(g.xyz,probs,feat,truncate=True)
    def scatter(mask):
        active = torch.from_numpy(mask)
        ray, d = active.nonzero(as_tuple=True)
        pixel = feat.permute(0,2,3,1).reshape(RAYS,-1)
        weight = flatten(probs)[ray,d,None]
        index = torch.from_numpy(pool.index[mask])
        xyz = torch.zeros((40000,pixel.shape[1]),dtype=pixel.dtype)
        xyz.index_add_(0,index,pixel[ray]*weight)
        return xyz.reshape(200,200,-1).permute(2,1,0)[None]
    below = scatter(pool.below | pool.both)
    side = scatter(pool.side)
    error = float((native-strict-below-side).abs().max())
    require(error < 2.e-4*max(1.,float(native.abs().max())), 'Mismatched BEV decomposition')
    fields = dict(full=native, strict=strict, below=below, side=side, delta=native-strict)
    scores = {k: v.double().square().sum((0,1)).T.contiguous().numpy().reshape(-1) for k,v in fields.items()}
    scores['dot'] = (below.double()*strict.double()).sum((0,1)).T.contiguous().numpy().reshape(-1)
    return {k:sums(mask,scores) for k,mask in query.items()}, error


def compare(origin, revised):
    """Compare endpoint and centre choices on the same feature addresses, not the same 3D rays."""
    good = revised.cls >= 0
    same = good & (origin.cls == revised.cls)
    labels = dict(n=np.ones(len(good),int), live=good, same_class=same,
                  same_voxel=same & (origin.voxel == revised.voxel),
                  same_index=same & (origin.d == revised.d),
                  same_near=same & (np.abs(origin.d-revised.d) <= 1))
    return {k:sums(mask,labels) for k,mask in groups(origin.cls).items()}
