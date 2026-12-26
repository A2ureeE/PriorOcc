"""Retain the identity of the front-loaded class from a column to its voxels.

An optional low-rank residual is added before conditional class normalization.
The same vertical operator acts on all 17 classes. A label permutation control
keeps the column, depth and reliability values, breaking the correspondence.
"""
import torch
from torch import nn

MODES = ('pooled','layers','wrong','shallow')


def evidence(compact):
    if compact.ndim!=4 or compact.size(1)!=71:
        raise ValueError('Expected the original 20 geometric and 51 semantic channels')
    b,_,h,w = compact.shape
    q = compact[:,20:].permute(0,2,3,1).reshape(b,h,w,3,17).float()
    # One uniform class unit maps to log(2). No support gives exactly zero.
    return torch.log1p(17*q.clamp_min(0.))


def features(q,mode):
    if q.shape[-2:]!=(3,17) or mode not in MODES:
        raise ValueError('Expected three class evidence rows')
    if mode=='pooled':
        return q.mean(-2,keepdim=True).expand_as(q)
    if mode=='wrong':
        return q.roll(5,-1)
    return q


class ColumnSemanticReadout(nn.Module):
    def __init__(self,mode,nz=16):
        super().__init__()
        if mode not in MODES or nz<1:
            raise ValueError('Unknown evidence routing')
        self.mode = mode
        self.height = nn.Parameter(torch.zeros(nz,3))

    def forward(self,scores,compact,indices=None):
        """Full training and forecast, or just the active pillars for 3D MAP."""
        q = evidence(compact).reshape(-1,3,17)
        if indices is not None:
            q = q.index_select(0,indices)
        q = features(q,self.mode)
        z = self.height
        if self.mode=='shallow':
            z = z.mean(0,keepdim=True).expand_as(z)
        if scores.shape[-2:]!=(len(z),17) or scores.numel()!=len(q)*len(z)*17:
            raise ValueError('Column-to-voxel identity lost')
        out = torch.baddbmm(scores.reshape(-1,len(z),17),z.expand(len(q),-1,-1),q)
        return out.reshape_as(scores)
