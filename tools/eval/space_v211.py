"""Batched lift for an unmodified pretrained spatial network.

The receiver of visual features is always the same 64-channel grid.
Additional factors are pairs of a scalar mass per depth and a per-ray
channel vector. They need no second spatial backbone or per-voxel MLP.
"""
from typing import NamedTuple
import torch


class Sites(NamedTuple):
    depth: torch.Tensor
    ray: torch.Tensor
    column: torch.Tensor
    batches: int
    rays: int


def frustum(intrinsics,poses):
    """Camera features use public endpoint samples and a fixed bottom crop."""
    b = len(intrinsics)
    if (b<1 or intrinsics.shape!=(b,6,3,3) or poses.shape!=(b,6,4,4)
            or poses.device!=intrinsics.device or intrinsics.dtype!=torch.float32
            or poses.dtype!=torch.float32):
        raise ValueError('Expected calibrated six-view frames')
    device = poses.device
    with torch.autocast(device_type=device.type,enabled=False):
        d,v,u = torch.meshgrid(torch.arange(1.,45.,.5,device=device),
                               torch.linspace(0.,255.,16,device=device),
                               torch.linspace(0.,703.,44,device=device),indexing='ij')
        units = torch.stack([u*(1./.44)*d,(v+140.)*(1./.44)*d,d],-1)
        sensors = poses.reshape(-1,4,4)
        rotation = sensors[:,:3,:3]@torch.linalg.inv(intrinsics.reshape(-1,3,3))
        xyz = units.reshape(1,-1,3)@rotation.transpose(1,2)+sensors[:,None,:3,3]
    return xyz.reshape(b*6,88,16,44,3)


def locations(xyz,*,floor_xy=False,floor_z=False,keep=None):
    """Keep the original lower-bound convention unless explicitly intervening."""
    if xyz.ndim!=5 or xyz.size(-1)!=3 or len(xyz)%6 or len(xyz)==0:
        raise ValueError('Wrong ray bundle')
    n,d,h,w,_ = xyz.shape
    grid = (xyz-xyz.new_tensor([-40.,-40.,-1.]))/xyz.new_tensor([.4,.4,6.4])
    xy = grid[...,:2]
    z = grid[...,2]
    a,c = (xy.floor() if floor_xy else xy).long().unbind(-1)
    height = (z.floor() if floor_z else z).long()
    good = (a>=0)&(a<200)&(c>=0)&(c<200)&(height==0)
    if keep is not None:
        if keep.shape!=good.shape or keep.dtype!=torch.bool:
            raise ValueError('Invalid depth support selection')
        good = good & keep
    at = good.flatten().nonzero().flatten()
    pix = (at//(d*h*w))*(h*w)+at%(h*w)
    col = c.flatten()[at]*200+a.flatten()[at]+(pix//(6*h*w))*40000
    return Sites(at,pix,col,n//6,n*h*w)


def pool(sites,prob,visual,*deltas):
    """Sparse batched sum. The caller chooses whether to conserve mass per ray."""
    if (prob.ndim!=4 or visual.ndim!=4 or len(prob)!=sites.batches*6
            or len(visual)!=len(prob) or prob.shape[2:]!=visual.shape[2:]
            or sites.rays!=len(prob)*prob.size(2)*prob.size(3)):
        raise ValueError('Unmatched ray tensors')
    width = visual.size(1)
    result = visual.new_zeros((sites.batches*40000,width),dtype=torch.float32)
    for p,x in ((prob,visual),*deltas):
        if p.shape!=prob.shape or x.shape!=visual.shape:
            raise ValueError('Unmatched depth or context factor')
        weights = p.flatten().index_select(0,sites.depth).float()
        feature = x.permute(0,2,3,1).reshape(-1,width).index_select(0,sites.ray).float()
        result.index_add_(0,sites.column,feature*weights[:,None])
    return result.reshape(sites.batches,200,200,width).permute(0,3,1,2).contiguous()


def distributions(model,features):
    if features.ndim!=4 or features.shape[1:]!=(256,16,44) or len(features)%6:
        raise ValueError('Need FPN frames')
    raw = model.depth(features)
    return raw[:,:88].float().softmax(1),raw[:,88:].float()


def lift(model,features,k,poses,*,drop='dense',floor_xy=False,floor_z=False):
    if drop not in ('dense','nucleus'):
        raise ValueError('Unsupported pooling mode')
    xyz = frustum(k,poses)
    p,x = distributions(model,features)
    keep = None
    if drop=='nucleus':
        keep = p>1./p.size(1)
        keep.scatter_(1,p.argmax(1,keepdim=True),True)
    sites = locations(xyz,floor_xy=floor_xy,floor_z=floor_z,keep=keep)
    return pool(sites,p,x)


def predict(model,features,k,poses,**kwargs):
    return model.spatial(lift(model,features,k,poses,**kwargs))
