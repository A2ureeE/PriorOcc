"""Learn a signed diagnostic at each image-depth bin and integrate it in log odds.

The zero of the 17 outputs represents no additional evidence relative to
free space. A missing ray never becomes background evidence. Geometry and
sample restriction are independent of both the predictor and the labels.
"""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from tools.eval import category_v290 as prior

ARMS = ('aligned','wrong','geometry','mean','classify','teacher','roll')
HIDDEN = {'aligned':'height','wrong':'displaced','geometry':'geometry','mean':'height',
          'teacher':'clear','roll':'roll','classify':'height','shift':'shift','erase':'height'}


class Stencil(NamedTuple):
    ray: torch.Tensor
    site: torch.Tensor
    basis: torch.Tensor
    mean: torch.Tensor
    address: torch.Tensor
    n: int


def hidden(cam,students,key):
    learner = students[key if key not in ('geometry','shift') else 'height']
    image = cam.image
    if key in ('displaced','shift'):
        image = prior.shift(image)
    if key=='geometry':
        image = torch.zeros_like(image)
    inputs = torch.cat([F.layer_norm(image.float(),(256,)),4.*cam.direction.float()],1)
    return learner.net[1](learner.net[0](inputs))


def project(p,valid,parents,field,n):
    """Reduce all contributions from a given ray to a given cell exactly once."""
    if (p.shape!=valid.shape or p.shape!=parents.shape or field.shape!=(*p.shape,5)
            or valid.dtype!=torch.bool or parents.dtype!=torch.long or n<=0):
        raise ValueError('Need matched ray parameters and camera locations')
    ray,depth = torch.where(valid)
    idx = parents[ray,depth]
    pair,inv = (idx*len(p)+ray).unique(return_inverse=True)
    a,b = pair%len(p),pair//len(p)
    w = p[ray,depth,None]
    moment = p.new_zeros((len(pair),6))
    moment.index_add_(0,inv,torch.cat((w,w*field[ray,depth]),1))
    per_ray = p.new_zeros((len(p),6)).index_add_(0,a,moment)
    average = per_ray/per_ray[:,:1].clamp_min(1.e-20)
    mass = p.new_zeros(n).index_add_(0,b,moment[:,0])
    norm = (mass*(1.+mass)).sqrt().clamp_min(1.e-20)
    basis = moment/norm[b,None]
    return Stencil(a,b,basis,basis[:,:1]*average[a],torch.arange(n,device=p.device),n)


def rays(cam):
    phi = prior.coordinates(cam.p,cam.direction[:,2],cam.origin,'height')
    return project(cam.p,cam.valid,prior.old.compact(cam.site,2),phi,80000)


def restrict(plan,choice):
    """For each query retain every ray voting on the same 2x2x2 support."""
    if choice.ndim!=1 or choice.dtype!=torch.long:
        raise ValueError('Need a list of compact indices')
    cells,back = choice.unique(return_inverse=True)
    dense = choice.new_full((plan.n,),-1)
    dense[cells] = torch.arange(len(cells),device=choice.device)
    b = dense[plan.site]
    i, = torch.where(b>=0)
    return Stencil(plan.ray[i],b[i],plan.basis[i],plan.mean[i],back,len(cells))


def to_cpu(plan):
    return Stencil(plan.ray.int().cpu(),plan.site.int().cpu(),plan.basis.cpu(),plan.mean.cpu(),
                   plan.address.int().cpu(),plan.n)


def cuda(plan):
    return Stencil(*(x.cuda(non_blocking=True) for x in plan[:5]),plan.n)


def accumulate(code,plan,mean=False):
    """Linear pooling permits summing the six moments before the class product."""
    if code.ndim!=2 or code.shape[1]!=102:
        raise ValueError('Need six coefficients per class')
    basis = plan.mean if mean else plan.basis
    coeff = code.index_select(0,plan.ray).view(-1,6,17)
    val = torch.bmm(basis[:,None,:],coeff).squeeze(1)
    pool = val.new_zeros((plan.n,17)).index_add_(0,plan.site,val)
    return pool.index_select(0,plan.address)


def add(prob,extra):
    if prob.shape!=(*extra.shape[:-1],18) or extra.shape[-1]!=17:
        raise ValueError('Unpaired prior and posterior')
    factor = 2.*torch.tanh(.5*extra)
    signed = prob*F.pad(factor.exp(),(0,1),value=1.)
    return signed/signed.sum(-1,keepdim=True).clamp_min(1.e-15)


def layer():
    obj = nn.Linear(96,102)
    with torch.no_grad():
        obj.weight.zero_()
        obj.bias.zero_()
    return obj


def volume(raw,design,features,head,mean=False):
    if raw.shape!=(200,200,16,18):
        raise ValueError('Expected a complete spatial grid')
    m = accumulate(head(features.float()),design,mean)
    child = prior.old.compact(torch.arange(640000,device=raw.device),2)
    return add(raw.float().softmax(-1).reshape(-1,18),m[child]).view_as(raw).half().contiguous()
