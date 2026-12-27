"""One-frame sparse CPU reference. Accepts the original half-precision cache.

The normalized 18-way posterior is materialized only for selected columns.
All gates see the same capacity budget, even the proposals they reject.
This module has no training data, masks, boxes, scoring or model loading.
"""
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import proposal_v182 as prop
from tools.eval import sparse_v174 as sparse

tp = sparse.full.m.tp


class Current(NamedTuple):
    raw: torch.Tensor
    xy: torch.Tensor
    source: torch.Tensor
    shape: object
    peak: np.ndarray


def selected(raw,block=8):
    """Compute the exact normalized car peak in small horizontal strips."""
    if (raw.ndim!=4 or raw.shape[-1]!=18 or raw.dtype!=torch.float16
        or raw.device.type!='cpu' or not raw.is_contiguous() or block<1):
        raise ValueError('Expected contiguous CPU FP16 posterior')
    peak = torch.empty(raw.shape[:2],dtype=torch.float32)
    for i in range(0,len(raw),block):
        x = raw[i:i+block].float()
        norm = x.sum(-1).clamp_min_(1.e-8)
        peak[i:i+block] = (x[...,4]/norm).amax(2)
        del x,norm
    sites = (peak>=1./19).nonzero()
    q = tp.normalized(raw[sites[:,0],sites[:,1]])
    label = q.argmax(-1)
    keep = (label==4).any(1)
    return peak.half().numpy(),sites[keep],label[keep],q[keep]


def prepare(raw,ctx,logits,s2e,K):
    if raw.shape!=(200,200,16,18):
        raise ValueError('Camera projection uses the registered 0.4 m grid')
    peak,xy,label,values = selected(raw)
    camera = sparse.camera_vectors(xy,ctx,logits,s2e,K)
    frame = dict(xy=xy.numpy(),label=label.numpy(),
                 scores=values[:,:,[4,7]].half().numpy(),camera=camera.numpy())
    return Current(raw,xy,values,prop.shape.components(frame,4),peak)


def propose(current,prior,pose,dt):
    """Return next state and the same proposals as the full implementation."""
    state = current.shape,current.peak
    return state,prop.propose(state,prior,pose,dt)


def forward(current,proposal,weights,k):
    """Forward transport only. Reverse capacity enters as a safety constraint.

    Lookup indices match shifted(...,'forward') even for zero-amount rows.
    Unlike the full implementation no dense 18-channel copy is allocated.
    """
    raw,xy,source,_,_ = current
    nx,ny,nz,nc = raw.shape
    if k not in (1,2) or not np.array_equal(xy.numpy(),proposal.xy):
        raise ValueError('Unknown horizon or source layout')
    gate = torch.as_tensor(weights,dtype=torch.float32)
    if (gate.shape!=(len(proposal.permit),) or not torch.isfinite(gate).all()
        or not ((gate>=0.) & (gate<=1.)).all()):
        raise ValueError('Expected one probability per group')
    g = torch.as_tensor(proposal.group,dtype=torch.int64)
    v = torch.as_tensor(proposal.velocity,dtype=torch.float32)
    step = torch.round(v*(.5*k/tp.probe.STEP)).long()[g]
    moving = step.ne(0).any(1)
    xy,step,g = xy[moving],step[moving],g[moving]
    plus,minus = xy+step,xy-step
    def valid(q):
        return ((q[:,0]>=0)&(q[:,0]<nx)&(q[:,1]>=0)&(q[:,1]<ny))
    def linear(q):
        return q[:,0]*ny+q[:,1]
    ok = valid(plus)
    both = ok & valid(minus)
    src,dst = linear(xy),linear(plus[ok])
    ids = torch.unique(torch.cat([src,dst]))
    lookup = torch.full((nx*ny+1,),-1,dtype=torch.long)
    lookup[ids] = torch.arange(len(ids))
    volume = raw.view(-1,nz,nc)
    out = tp.normalized(volume[ids])
    if not both.any():
        return lookup,out,dict(debit=0.,delivered=0.,columns=len(src),outside=0.)
    peak,cls = source[moving][both].max(-1)
    desired = peak*((cls==4)|(cls==7))
    scale = torch.ones_like(peak)
    for direct,target in ((True,plus[both]),(False,minus[both])):
        unique,take = torch.unique(linear(target),return_inverse=True)
        need = out.new_zeros(len(unique),nz).index_add_(0,take,desired)
        if direct:
            room = out[lookup[unique],:,17]
        else:
            # The reverse-only destinations need their free channel alone.
            x = volume[unique].float()
            room = x[...,17]/x.sum(-1).clamp_min_(1.e-8)
        scale = torch.minimum(scale,(room/need.clamp_min_(1.e-8))[take])
    mass = peak*(scale*(cls==4)*gate[g[both],None])
    debit = out.new_zeros(len(ids),nz)
    debit[lookup[src[both]]] = mass
    incoming = torch.zeros_like(debit).index_add_(0,lookup[linear(plus[both])],mass)
    room = out[...,17]+debit
    received = incoming*(room/incoming.clamp_min(1.e-8)).clamp_max_(1.)
    out[...,4] += received-debit
    out[...,17] = (room-received).clamp_min_(0.)
    if (not torch.isfinite(out).all() or (out< -1.e-6).any()
        or ((out.sum(-1)-1.).abs()>1.e-5).any() or
        not torch.isclose(mass.sum(),received.sum(),rtol=1.e-5,atol=1.e-5)):
        raise ValueError('Mass conservation')
    return lookup,out,dict(debit=float(mass.sum()),delivered=float(received.sum()),
                            columns=len(src),outside=0.)
