"""A 2D semantic function queried at the physical centre of a voxel.

One voxel has one training vote, regardless of the number of views or
depth samples falling in it. Screen offsets use the same crop as M1.
"""
from typing import NamedTuple
import math
import torch
from torch import nn
from torch.nn import functional as F
from tools.eval import frustum_v262 as rays, category_v290 as prior

KINDS = ('flat','range','offset','displaced','teacher','roll')
TESTS = ('normal','image','flip','remove','fixed')
RAYS = 4224


class Points(NamedTuple):
    cell: torch.Tensor       # one entry per (observed camera, point)
    ray: torch.Tensor        # four spatial neighbors of a projection
    factor: torch.Tensor     # probability of responsibility across all neighbors/views
    features: torch.Tensor   # (...,4,7)
    total: int


class Student(nn.Module):
    def __init__(self,kind='offset'):
        super().__init__()
        if kind not in KINDS:
            raise ValueError('Unknown position conditioning')
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(259,88),nn.SiLU(),nn.Linear(88,136))

    def forward(self,image,direction,mode='normal'):
        if image.shape!=(len(direction),256) or direction.shape!=(len(image),3) or mode not in TESTS:
            raise ValueError('Need image features with corresponding directions')
        if (self.kind=='displaced')!=(mode=='image'):
            image = prior.shift(image)
        output = self.net(torch.cat((F.layer_norm(image.float(),(256,)),4.*direction),-1))
        return output.view(-1,8,17)


def normalize(cell,w,size):
    denom = w.new_zeros(size).index_add_(0,cell,w.sum(1))
    return w/denom[cell,None].clamp_min(1.e-15)


def coordinates(xyz,k,pose,p):
    if p.shape!=(RAYS,88) or p.device!=xyz.device:
        raise ValueError('Original six-view depth distribution is required')
    a = rays.lookup(xyz,k,pose)
    # Recover the same continuous coordinates from the bilinear weights.
    # A duplicated border index has zero weight on its right or bottom.
    col = (a.rays%44).float()
    row = ((a.rays%704)//44).float()
    dx = (col*a.coeff).sum(1,keepdim=True)-col
    dy = (row*a.coeff).sum(1,keepdim=True)-row
    q = rays.interp(p,a)
    r = rays.interp((2.*p.cumsum(1)-p-1.).clamp(-1.,1.),a)
    z = ((xyz[a.cell,2:3]-2.2)/3.2).clamp(-1.,1.).expand_as(r)
    phi = torch.stack([r,1.-r.square(),torch.log1p(88.*q)/math.log(89.),z,z.square(),dx,dy],2)
    tail = (.5*(1.-r)).clamp(0.,1.)
    # A vanishing tail supplies no reliable range preference. Fall back
    # to unweighted view averaging without losing otherwise valid points.
    w = tail*a.coeff
    strength = w.new_zeros(len(xyz)).index_add_(0,a.cell,w.sum(1))
    w = torch.where(strength[a.cell,None]>1.e-10,w,a.coeff)
    return Points(a.cell,a.rays,normalize(a.cell,w,len(xyz)),phi,len(xyz))


def field(values,sites,kind,mode='normal'):
    if kind not in KINDS and kind!='old':
        raise ValueError('Unknown field')
    if mode not in TESTS or values.ndim!=3 or values.shape[-1]!=17:
        raise ValueError('Mismatched image function')
    data = values[sites.ray]
    if kind=='flat' or mode=='fixed':
        return data[:,:,0]
    f = sites.features
    if kind in ('range','old') or mode=='remove':
        f = f[:,:,:5]
    elif mode=='flip':
        f = torch.cat([f[:,:,:5],-f[:,:,5:]],2)
    n = f.size(-1)
    base = data[:,:,0]
    return base+(f[:,:,:,None]*data[:,:,1:n+1]).sum(2)


def priority(sites,teacher):
    if teacher.shape!=sites.factor.shape:
        raise ValueError('Need aligned support for the observed class')
    center = teacher.new_zeros(sites.total).index_add_(0,sites.cell,(sites.factor*teacher).sum(1))
    return sites.factor*(1.+teacher-center[sites.cell,None])


def fuse(logits,sites,teacher=None):
    if logits.shape!=(*sites.ray.shape,17):
        raise ValueError('One categorical vote per image neighbor')
    weight = sites.factor[...,None]
    if teacher is None:
        values = logits*weight
    else:
        # Keep exactly the usual inference value. Alter only the spatial
        # assignment of the voxel loss to its neighboring image rays.
        alternative = priority(sites,teacher.detach())[...,None]
        values = logits.detach()*weight+(logits-logits.detach())*alternative
    return logits.new_zeros(sites.total,17).index_add_(0,sites.cell,values.sum(1))


def predict(values,sites,kind,mode='normal',teacher=None):
    return fuse(field(values,sites,kind,mode),sites,teacher)


def old_image(student,image,direction):
    z,a = student.parameters_at(image,direction)
    return torch.cat([z[:,None],a],1)
