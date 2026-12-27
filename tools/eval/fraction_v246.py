"""Area-weighted transport at measured or extrapolated poses.

Coordinates are in metres, X first. Every output supplies its own source
weights, independent of any query mask. Missing observations stay zero.
"""
import torch
import numpy as np

MODES = ('nearest','linear','past','current','hellinger','geometric','conditional')


def stencil(transforms,device='cpu'):
    """Bilinear support around transformed cell centres. Edge extension only
    up to the original nearest-sampling boundary, never outside the grid.
    """
    mat = torch.as_tensor(np.linalg.inv(np.asarray(transforms,dtype=np.float64)),device=device)
    if mat.shape!=(2,3,3):
        raise ValueError('Expected two planar world paths')
    r = torch.arange(40000,device=device)
    xy = torch.stack([r//200-99.5,r%200-99.5],1).double()
    pos = xy@mat[:,:2,:2].transpose(1,2)+(mat[:,:2,2:3]/.4).transpose(1,2)+99.5
    j = (pos+.5).floor().long()
    valid = ((j>=0)&(j<200)).all(-1)
    nearest = (j[...,0]*200+j[...,1]).masked_fill(~valid,-1)
    lo = pos.floor().long()
    u,v = (pos-lo).float().unbind(2)
    shifts = torch.tensor([[0,0],[0,1],[1,0],[1,1]],device=device)
    source = (lo[:,:,None]+shifts).clamp(0,199)
    loc = source[...,0]*200+source[...,1]
    weight = torch.stack([(1.-u)*(1.-v),(1.-u)*v,u*(1.-v),u*v],-1)*valid[...,None]
    return nearest,loc,weight


def normalize(p):
    return p/p.sum(-1,keepdim=True).clamp_min(1.e-12)


def read(volume,ix,z):
    return volume.view(-1,18)[ix.clamp_min(0)*16+z].float()*(ix>=0)[...,None]


def interpolate(volume,xy,z,stencil,j):
    """Return the nearest origin and three barycentres in probability space."""
    n,cols,w = (value[j,xy] for value in stencil)
    near = read(volume,n,z)
    if j==0 and (cols[:,0]==xy).all() and (w[:,0]==1.).all():
        return (near,)*4
    p = normalize(read(volume,cols,z[:,None]))
    valid = (n>=0)[:,None]
    def avg(u):
        return (w[:,:,None]*u).sum(1)
    linear = avg(p)
    hellinger = normalize(avg(p.sqrt()).square())
    log_pool = avg(p.clamp_min(1.e-7).log()).softmax(-1)*valid
    return near,linear,hellinger,log_pool


def distributions(now,old,stencil,selected):
    """Two world paths can move, both local paths remain exactly fixed."""
    xy,z = selected//16,selected%16
    a = interpolate(now,xy,z,stencil,0)
    b = interpolate(old,xy,z,stencil,1) if old is not None else (torch.zeros_like(a[0]),)*4
    here = now.view(-1,18)[selected].float()
    prior = old.view(-1,18)[selected].float() if old is not None else torch.zeros_like(here)

    def conditional(x):
        # Keep the interpolated occupied probability. Reduce averaging
        # across different class posteriors using the Hellinger mean.
        return torch.cat([normalize(x[2][:,:17])*x[1][:,:17].sum(1,keepdim=True),x[1][:,17:]],1)

    for left,right in [(a[0],b[0]),(a[1],b[1]),(a[0],b[1]),(a[1],b[0]),
                       (a[2],b[2]),(a[3],b[3]),(conditional(a),conditional(b))]:
        # The two unused contrast slots are not read by fixed_flux.
        yield torch.stack([left,right,here,prior,here,prior],1)
