"""Ask the image prior about a physical cell, including unsplatted cells.

Each ray supplies class evidence, a surface probability along the ray and
an optional depth-conditioned class residual. All values depend on the
current image or camera calibration. No fitted pixel, camera or scene IDs.
"""
from typing import NamedTuple
import torch
from tools.eval import ownership_v221 as role

MODES = ('flat','survive','behind','density','paired','reverse','mismatch','uniform')


class Lookup(NamedTuple):
    cell: torch.Tensor     # in X,Y,Z order
    rays: torch.Tensor     # four neighbors, flat camera,row,column
    coeff: torch.Tensor
    depth: torch.Tensor    # continuous camera Z
    size: int


def centers(factor,device,dtype=torch.float32):
    if factor not in (1,2,4,8):
        raise ValueError('Invalid isotropic grid')
    axes = [(torch.arange(n//factor,dtype=dtype,device=device)+.5)*(.4*factor)+lo
            for n,lo in ((200,-40.),(200,-40.),(16,-1.))]
    return torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)


def project(xyz,k,pose):
    """Invert the exact crop and camera-to-current-ego transform used in v21.1."""
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or k.shape!=(1,6,3,3) or pose.shape!=(1,6,4,4)
            or k.device!=xyz.device or pose.device!=xyz.device or k.dtype!=xyz.dtype or pose.dtype!=xyz.dtype):
        raise ValueError('One calibrated six-camera view required')
    # Cameras are rigidly mounted. Explicit inverse also allows rounded calibrations.
    rot = torch.linalg.inv(pose[0,:,:3,:3])
    cam = (xyz[None]-pose[0,:,None,:3,3])@rot.transpose(-1,-2)
    uvw = cam@k[0].transpose(-1,-2)
    z = cam[...,2]
    uv = uvw[...,:2]*(.44/uvw[...,2:3].clamp_min(.001))
    return uv[...,0],uv[...,1]-140.,z


def lookup(points,k,pose):
    u,v,z = project(points,k,pose)
    valid = (z>=1.)&(z<45.)&(u>=0.)&(u<=703.)&(v>=0.)&(v<=255.)
    view,cell = torch.where(valid)
    xx = u[view,cell]*(43./703.)
    yy = v[view,cell]*(15./255.)
    l = xx.floor().long().clamp(0,43)
    t = yy.floor().long().clamp(0,15)
    r = (l+1).clamp_max(43)
    b = (t+1).clamp_max(15)
    dx,dy = (xx-l).clamp(0.,1.),(yy-t).clamp(0.,1.)
    rays = view[:,None]*704+torch.stack([t*44+l,t*44+r,b*44+l,b*44+r],1)
    coeff = torch.stack([(1.-dy)*(1.-dx),(1.-dy)*dx,dy*(1.-dx),dy*dx],1)
    return Lookup(cell,rays,coeff,z[view,cell],len(points))


def interp(table,sites):
    """Linear interpolation of cell-centered depth entries, same camera only."""
    d = ((sites.depth-1.)*2.).clamp(0.,87.)[:,None]
    i = d.floor().long()
    a = table[sites.rays,i]
    b = table[sites.rays,(i+1).clamp_max(87)]
    return a+(b-a)*(d-i)


def features(sites,p,z,a,active,mode):
    if (mode not in MODES or p.shape!=(4224,88) or z.shape!=(4224,17) or a.shape!=p.shape
            or active.shape!=p.shape or active.dtype!=torch.bool):
        raise ValueError('Unregistered image prior')
    if mode=='mismatch':
        def rotate(x):
            return x.view(6,16,44,-1).roll(22,2).reshape_as(x)
        z,a = rotate(z),rotate(a)
    depth = interp(p,sites)
    tail = interp((1.-p.cumsum(1)+.5*p).clamp(0.,1.),sites)
    plan = role.assign(p,active,a,z,'reverse' if mode=='reverse' else 'paired')
    marginal = plan.classes
    if mode=='uniform':
        marginal = torch.full_like(marginal,1./17.)
    if mode=='flat':
        trust = torch.ones_like(depth)
    elif mode=='behind':
        trust = 1.-tail
    elif mode=='density':
        trust = depth
    else:
        trust = tail
    weight = trust*sites.coeff
    vote = marginal[sites.rays]
    if mode in ('paired','reverse','mismatch'):
        # Interpolate conditional probabilities. Unsupported points stay
        # neutral without claiming the missing depth mass is zero visibility.
        frac = plan.delta/torch.where(plan.mass>0.,plan.mass,1.)
        vote = vote+interp(frac,sites)[:,:,None]*plan.contrast[sites.rays]
        vote = vote.clamp_min(0.)
    joint = torch.bmm(weight[:,None],vote).squeeze(1)
    raw = torch.cat([joint,weight.sum(1,keepdim=True),(tail*sites.coeff).sum(1,keepdim=True),
                     sites.coeff.sum(1,keepdim=True)],1)
    return p.new_zeros((sites.size,20)).index_add_(0,sites.cell,raw)


def trace(sites,p,z,a,active,mode):
    m = features(sites,p,z,a,active,mode)
    return torch.cat([(m[:,:17]/(1.+m[:,17:18])).sqrt(),m[:,17:].log1p()],1)


def inputs(k,e,xyz,p,z,a,active,factor=2):
    if xyz.shape!=(6,88,16,44,3):
        raise ValueError('Invalid ray dimensions')
    grid = centers(factor,p.device,p.dtype)
    return lookup(grid,k,e),role.flatten(p),role.flatten(z),role.flatten(a),role.flatten(active)
