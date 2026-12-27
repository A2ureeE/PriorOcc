"""Reconstruct class-specific positions inside 2x2x2 cells from continuous camera rays."""
import torch
from tools.eval import subcell_v323 as sensor

MODES = ('common','category','displaced','independent','reverse','atoms','discrete')


def children(parent):
    offsets = parent.new_tensor([0,1,16,17,3200,3201,3216,3217])
    start = (parent//800)*6400+(parent//8%100)*32+(parent%8)*2
    return start[:,None]+offsets[None]


def factors(xyz):
    if xyz.shape[-1]!=3:
        raise ValueError('Three normalized positions required')
    x,y,z = xyz.clamp(-1.,1.).unbind(-1)
    return torch.stack([(1.+a*x)*(1.+b*y)*(1.+c*z)
                        for a in (-1.,1.) for b in (-1.,1.) for c in (-1.,1.)],-1)


def expand(rays,check=False):
    ids = rays.site
    parent,back = torch.unique(sensor.model.old.compact(ids,2),sorted=True,return_inverse=True)
    unit = ((rays.xyz-sensor.center(ids,2))/.4).clamp(-1.,1.)
    amount = rays.votes['category']
    index = children(parent)
    def group(values):
        return values.new_zeros(len(parent),*values.shape[1:]).index_add_(0,back,values)
    mass = group(amount)
    def centroid(weights):
        moment = group(unit[:,None,:]*weights[:,:,None])
        return moment/group(weights).clamp_min(1.e-20)[:,:,None]
    def layout(value):
        if check:
            if (not value.isfinite().all() or (value<0.).any()):
                raise ValueError('Invalid ray evidence')
            torch.testing.assert_close(value.mean(2),mass,rtol=3.e-5,atol=3.e-6)
        return value.transpose(1,2)
    if check:
        torch.testing.assert_close(mass.sum(1),group(rays.mass),rtol=3.e-5,atol=3.e-6)
    # Same 17 masses in every arm. A displaced prior only changes the within-cell allocation.
    common = centroid(rays.mass[:,None])
    yield 'common',index,layout(mass[:,:,None]*factors(common))
    for key in ('category','displaced','independent'):
        center = centroid(rays.votes[key])
        if key=='category':
            negative = -center
        yield key,index,layout(mass[:,:,None]*factors(center))
    yield 'reverse',index,layout(mass[:,:,None]*factors(negative))
    influence = factors(unit)
    dense = torch.stack([group(amount*w[:,None]) for w in influence.unbind(-1)],-1)
    yield 'atoms',index,layout(dense)
    slot = ((ids//3200%2)*4+(ids//16%2)*2+(ids%2))
    values = amount.new_zeros(len(parent)*8,17).index_add_(0,8*back+slot,amount*8.)
    yield 'discrete',index,layout(values.view(-1,8,17).transpose(1,2))


def cues(rays,check=False):
    for tag,index,value in expand(rays,check):
        q = (value/(1.+value.sum(-1,keepdim=True))).sqrt().half()
        hint = q.new_zeros(640000,20)
        hint[index.reshape(-1),:17] = q.reshape(-1,17)
        yield tag,hint
