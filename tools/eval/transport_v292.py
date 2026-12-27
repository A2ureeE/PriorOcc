"""Image-conditioned reassignment inside one visual lift.

No new image backbone or 3D convolution. The trainable map is applied once
after a scatter of 17 channels. For the signed variant, shifting any row by
a common feature vector has no effect, including on a partially visible ray.
"""
from typing import NamedTuple
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from tools.eval import field_v290 as field

x,m = field.x,field.m
t,o = x.t,x.o
ARMS = ('signed','signed_wrong','joint','mean','joint_wrong')
STUDENTS = ('height','displaced')


class Support(NamedTuple):
    rows: torch.Tensor
    bins: torch.Tensor
    column: torch.Tensor
    valid: torch.Tensor


class Chart(NamedTuple):
    grid: torch.Tensor
    camera: field.Camera
    support: Support
    scale: torch.Tensor


def restrict(sites,physical,valid,location=None):
    """Index BEV using the sites actually used for the RGB projection.

    Column order is y * 200 + x. A sample just outside a boundary under a
    different rounding convention cannot donate its class or its feature.
    """
    if (physical.shape!=valid.shape or physical.dtype!=torch.bool or valid.dtype!=torch.bool
            or sites.batches!=1 or sites.rays!=4224 or valid.shape!=(4224,88)):
        raise ValueError('A single calibrated six-view sample is required')
    row = sites.ray
    d = (sites.depth//704)%88
    used = physical[row,d]&valid[row,d]
    if location is not None:
        # Tensor division and multiplication by a reciprocal can round a
        # micrometre-scale boundary to adjacent cells. Do not reassign an atom
        # between two different native addresses. Base RGB stays untouched.
        pos = location[row,d]
        used = used & ((pos//16%200)*200+pos//3200==sites.column)
    kept = torch.where(used)[0]
    a,b,c = (v.index_select(0,kept) for v in (row,d,sites.column))
    actual = torch.zeros_like(valid)
    actual[a,b] = True
    return Support(a,b,c,actual)


def prepare(net,image,k,e):
    """Return the frozen appearance projection without a second student."""
    base,other = field.control.prev.separate(image)
    xyz = t.space.frustum(k,e)
    p,v = t.space.distributions(net,base)
    native,sites = t.space.locations(xyz),x.c.quick.sites(xyz,p,'top2')
    def total(s):
        return p.new_zeros(1).index_add_(0,s.column//40000,p.flatten()[s.depth])
    full,thin = total(native),total(sites)
    scale = torch.where(thin>0,full/thin.clamp_min(1.e-20),torch.ones_like(thin))
    physical = o.flatten(x.joint.q.effective(xyz,sites))
    loc,valid = map(o.flatten,field.f.labels.cell_indices(xyz))
    active = restrict(sites,physical,valid,loc)
    original = t.space.pool(sites,p,v)*scale[:,None,None,None]
    # The frozen visual control only uses z to infer shape in blind mode.
    mat = SimpleNamespace(p=p,x=v,sites=sites,z=p.new_zeros((4224,17)),valid=valid,
                          physical=physical,original=original,scale=scale,loc=loc)
    grid = field.visual.distribute(mat,'blind')
    return Chart(grid,field.register(mat,other,k,e),active,scale)


def separate(weights,probability,rays,nray):
    if (probability.shape!=(len(weights),17) or weights.ndim!=1 or rays.shape!=weights.shape):
        raise ValueError('Misaligned class and depth probabilities')
    joint = weights[:,None]*probability
    total = weights.new_zeros(nray).index_add_(0,rays,weights)
    assigned = joint.new_zeros((nray,17)).index_add_(0,rays,joint)
    mean = assigned/torch.where(total>0,total,torch.ones_like(total))[:,None]
    independent = weights[:,None]*mean.index_select(0,rays)
    return joint,independent,joint-independent


def pool(columns,mass,scale,size=40000):
    if mass.shape!=(len(columns),17) or scale.numel()!=1:
        raise ValueError('Need one sensor group')
    return mass.new_zeros((size,17)).index_add_(0,columns,mass)*scale


def maps(student,chart,names,check=False,wrong=False):
    active = chart.support
    camera = chart.camera
    rows,bins,columns,valid = active
    if not names or any(k not in ('mean','signed','joint','reverse','minus') for k in names):
        raise ValueError('Unknown allocation')
    image = m.shift(camera.image) if wrong or student.kind=='displaced' else camera.image
    z,a,phi = student.field(image,camera.direction,camera.origin,camera.p)
    q = m.evaluate(z,a,phi,rows,bins).softmax(1)
    w = camera.p[rows,bins]
    j,b,r = separate(w,q,rows,len(z))
    values = dict(joint=j,mean=b,signed=r,minus=-r)
    if 'reverse' in names:
        values['reverse'] = m.reverse_mass(camera.p,valid,rows,bins,j)
    if check:
        torch.testing.assert_close(valid.sum(),valid.new_tensor(len(rows),dtype=torch.int64))
        torch.testing.assert_close(j.sum(1),w,atol=1.e-6,rtol=1.e-5)
        torch.testing.assert_close(b.sum(1),w,atol=1.e-6,rtol=1.e-5)
        zeros = z.new_zeros(z.shape)
        torch.testing.assert_close(zeros.index_add(0,rows,r),zeros,atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(r.sum(1),torch.zeros_like(w),atol=1.e-6,rtol=1.e-5)
    return {k:pool(columns,values[k],chart.scale) for k in names}


def designs(students,chart,arms,check=False):
    values = {}
    for key in STUDENTS:
        items = {arm:arm.split('_')[0] for arm in arms if
                 ('displaced' if arm.endswith('_wrong') else 'height')==key}
        if items:
            prior = students[key]
            if prior.kind!=key:
                raise ValueError('Unmatched student')
            got = maps(prior,chart,list(items.values()),check)
            for label,kind in items.items():
                values[label] = got[kind]
    if set(values)!=set(arms):
        raise ValueError('Missing experiment')
    return values


def write(grid,design,weight):
    """Per-frame pooled design and a shared class to appearance map."""
    if (grid.ndim!=4 or design.shape!=(len(grid),grid.size(2)*grid.size(3),17)
            or weight.shape!=(17,grid.size(1))):
        raise ValueError('Incompatible feature grids')
    value = (design@weight).transpose(1,2).reshape_as(grid)
    return grid+value


def sparse_spatial(net,bev,positions):
    """Evaluate the exact frozen M1 head only at training draws."""
    if (bev.ndim!=4 or positions.ndim!=2 or len(bev)!=len(positions)
            or positions.dtype!=torch.long or net.training):
        raise ValueError('Training requires an eval-mode spatial network')
    a = net.stages[0](bev)
    deep = net.stages[2](net.stages[1](a))
    merged = torch.cat([a,F.interpolate(deep,scale_factor=4,mode='bilinear',align_corners=True)],1)
    large = net.upsample(net.combine(merged))
    hidden = net.final(large).relu().permute(0,3,2,1)
    b = torch.arange(len(bev),device=bev.device)[:,None]
    xy,z = positions//16,positions%16
    sampled = hidden[b,xy//200,xy%200]
    cols = net.head(sampled).reshape(*positions.shape,16,18)
    return cols[b,torch.arange(positions.size(1),device=bev.device)[None],z].float()
