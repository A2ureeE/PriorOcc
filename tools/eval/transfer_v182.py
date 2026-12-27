"""Shared-capacity vehicle edits and isolated training labels.

Only the guards() and training_labels() helpers access annotations. The
readout uses exactly the same fixed_flux heads and causal world coordinates
as the frozen reference. A gate can reduce, never expand, an admitted edit.
"""
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import transport_probe_v119 as tp


class Transfer(NamedTuple):
    xy: torch.Tensor
    velocity: torch.Tensor
    group: torch.Tensor
    k: int
    share: torch.Tensor
    amount: torch.Tensor
    columns: int
    groups: int


def plan(now,p,k):
    if k not in (1,2):
        raise ValueError('Short forecast only')
    xy = torch.as_tensor(p.xy,dtype=torch.int64)
    group = torch.as_tensor(p.group,dtype=torch.int64)
    vel = torch.as_tensor(p.velocity,dtype=torch.float32)[group]
    share = tp.matched_weight(now,xy,vel,k,torch.ones(len(xy)))
    source = now[xy[:,0],xy[:,1]]
    share *= source.argmax(-1)==4
    return Transfer(xy,vel,group,k,share,source[...,4]*share,now.shape[1],len(p.permit))


def patch(now,p,gate,mode):
    weights = torch.as_tensor(gate,dtype=torch.float32)
    if (weights.shape!=(p.groups,) or not torch.isfinite(weights).all()
        or (weights<0).any() or (weights>1).any()):
        raise ValueError('Expected a gate within [0,1] for every proposal')
    share = p.share*weights[p.group,None]
    out = tp.shifted(now,p.xy,p.velocity,p.k,mode,share)
    r = out[2]
    if r['outside'] or not np.isclose(r['debit'],r['delivered'],atol=1.e-5,rtol=1.e-5):
        raise ValueError('Unbalanced moving mass')
    return out


def edits(p):
    """Combine same-component incoming and outgoing mass at each voxel."""
    coords = (p.amount>0).nonzero()
    if not len(coords):
        return np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.float32)
    j,z = coords.T
    src = p.xy[j]
    dst = src+torch.round(p.velocity[j]*(.5*p.k/.4)).long()
    nz = p.amount.shape[1]
    idx = lambda q: ((q[:,0]*p.columns+q[:,1])*nz+z).numpy()
    ids = np.concatenate([idx(src),idx(dst)])
    mass = p.amount[j,z].numpy()
    weights = np.concatenate([-mass,mass])
    group = np.tile(p.group[j].numpy(),2)
    order = np.lexsort((ids,group))
    ids,group,weights = (x[order] for x in (ids,group,weights))
    starts = np.r_[0,np.flatnonzero((np.diff(ids)!=0)|(np.diff(group)!=0))+1]
    delta = np.add.reduceat(weights,starts)
    keep = delta!=0.
    return group[starts][keep],ids[starts][keep],delta[keep]


def isolated(old,now,table,selected,head,p):
    """Read all independent, one-group counterfactuals via a sparse join.

    Several target queries can sample one source voxel and several groups
    can contribute to one query. Keep each (query, group) separate.
    """
    g,source,delta = edits(p)
    if not len(g):
        return (np.empty(0,np.int64),)*3
    nz = now.shape[2]
    selected = selected.numpy()
    q = table.numpy()[selected//nz,0].astype(np.int64)*nz+selected%nz
    order = np.argsort(q)
    static = q[order]
    lo = np.searchsorted(static,source,side='left')
    count = np.searchsorted(static,source,side='right')-lo
    if not count.sum():
        return (np.empty(0,np.int64),)*3
    pos = np.repeat(np.arange(len(g)),count)
    rank = np.arange(len(pos))-np.repeat(count.cumsum()-count,count)
    idx = order[lo[pos]+rank]
    u = torch.from_numpy(selected[idx])
    i = table[u//nz,1].long()
    past = old.reshape(-1,18)
    active = now.reshape(-1,18)
    a = active[source[pos]].clone()
    change = torch.from_numpy(delta[pos])
    a[:,4] += change
    a[:,17] -= change
    if (a< -1.e-6).any() or not torch.allclose(a.sum(1),torch.ones(len(a)),atol=1.e-5):
        raise ValueError('Invalid isolated update')
    b = past[i.clamp_min(0)*nz+u%nz]*(i>=0)[:,None]
    y = tp.fixed(a.clamp_min(0.),b,active[u],past[u],head,p.k)
    return g[pos],idx,y.numpy()


def guards(before,groups,idx,after,regions,n):
    """Any individual loss flags a candidate even if a different track gains."""
    delta_joint = np.zeros((n,len(regions)))
    delta_static = np.zeros((n,len(regions)),dtype=np.int64)
    dh = (after==4).astype(np.int64)-(before[idx]==4)
    dr = (after!=17).astype(np.int64)-(before[idx]!=17)
    for j,(a,b) in enumerate(regions):
        pos = np.isin(idx,a)
        gain = np.bincount(groups[pos],weights=dh[pos],minlength=n)
        if not len(b):
            delta_static[:,j] = gain.astype(np.int64)
            continue
        neg = np.isin(idx,b)
        stale = np.bincount(groups[neg],weights=dr[neg],minlength=n)
        h,z = (before[a]==4).mean(),(before[b]!=17).mean()
        delta_joint[:,j] = (h+gain/len(a))*(1.-z-stale/len(b))-h*(1.-z)
    return dict(static_delta=delta_static.sum(1),joint_delta=delta_joint.sum(1),
                static_loss=(delta_static<0).any(1),joint_loss=(delta_joint< -1.e-10).any(1))


def training_labels(truth,before,groups,idx,after,regions,n):
    """Only on the training side of the outer fold."""
    diff = (after==4).astype(np.int64)-(before[idx]==4)
    valid = truth[idx]==4
    out = guards(before,groups,idx,after,regions,n)
    out.update(tp=np.bincount(groups,weights=diff*valid,minlength=n).astype(np.int64),
               fp=np.bincount(groups,weights=diff*~valid,minlength=n).astype(np.int64),
               visible_affected=np.bincount(groups,minlength=n),
               changed=np.bincount(groups,weights=(diff!=0),minlength=n).astype(np.int64))
    return out
