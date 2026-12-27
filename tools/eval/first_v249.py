"""Change what a calibrated camera ray sees, keeping its hidden volume.

For one ray of independent categorical voxels, assign an arbitrary target
law to first-hit (distance, class) events. The conditional distribution of
all cells BEHIND a chosen event stays unchanged. Marginalization is exact
for that ray. Overlapping rays produce separate proposals, not a claim of
a joint solution for an entire multi-view scene.
"""
from typing import NamedTuple
import torch


class Events(NamedTuple):
    mass: torch.Tensor
    miss: torch.Tensor


MODES = ('conditional','soft','independent','depth','direct','group','flat','near','reverse','spatial')


def prefix(x):
    return torch.cat((torch.zeros_like(x[:,:1]),x[:,:-1].cumsum(1)),1)


def render(p,valid):
    """Probabilities of first-hit events and of no hit. Invalid sites are transparent."""
    if p.ndim!=3 or p.shape[1]<1 or p.shape[2]<2 or p.shape[:2]!=valid.shape or valid.dtype!=torch.bool:
        raise ValueError('Need ordered per-ray categorical probabilities')
    free = torch.where(valid,p[:,:,-1],1.)
    trans = torch.cumprod(free,1)
    before = torch.cat([torch.ones_like(free[:,:1]),trans[:,:-1]],1)
    return Events((valid*before)[:,:,None]*p[:,:,:-1],trans[:,-1:])


def change(events,q,mode='conditional',depth=None,group=None):
    """Hold no-hit probability fixed, control allocation over hit events.

    conditional: replace only the class marginal, preserve P(depth|class).
    independent: erase class-depth dependence but preserve P(depth|hit).
    depth: replace the distance marginal only, preserve P(class|depth).
    direct: replace both marginals with a separable target.
    """
    r = events.mass
    if (mode not in MODES or not q.shape==(len(r),r.size(2)) or
            q.device!=r.device or not q.is_floating_point()):
        raise ValueError('Inconsistent target or control')
    c = r.sum(1)
    at = r.sum(2)
    hit = c.sum(1,keepdim=True)
    # Absolute continuity. A missing class cannot be invented on a ray
    # where it had exactly zero probability everywhere.
    def total(u,ref):
        support = u*(ref>0)
        amount = support.sum(1,keepdim=True)
        norm = support/torch.where(amount>0,amount,torch.ones_like(amount))
        return torch.where(amount>0,norm*hit,ref)
    def ratio(num,den):
        return num/torch.where(den>0,den,torch.ones_like(den))
    target = total(q,c)
    if mode=='soft':
        target = total((q*c).clamp_min(0.).sqrt(),c)
    if mode=='group':
        if group is None or group.ndim!=2 or group.shape[0]!=q.shape[1]:
            raise ValueError('A partition of classes is required')
        share = total(q@group,c@group)
        target = c*(ratio(share,c@group)@group.T)
    if mode=='spatial':
        return events
    if mode in ('depth','direct'):
        if depth is None or depth.shape!=at.shape:
            raise ValueError('Missing image depth')
        amount = total(depth,at)
        if mode=='depth':
            new = ratio(r,at[:,:,None])*amount[:,:,None]
        else:
            new = ratio(amount,hit)[:,:,None]*target[:,None]
    elif mode in ('near','reverse'):
        # Controls put all predicted labels at one supported depth.
        idx = (at>0).long().argmax(1) if mode=='near' else at.size(1)-1-(at>0).flip(1).long().argmax(1)
        new = torch.zeros_like(r).scatter_(1,idx[:,None,None].expand(-1,1,q.size(1)),target[:,None])
    elif mode=='flat':
        new = ratio(total(torch.ones_like(at),at),hit)[:,:,None]*target[:,None]
    elif mode=='independent':
        new = ratio(at,hit)[:,:,None]*target[:,None]
    else:
        # Divide before multiplying to avoid amplifying tiny likelihoods.
        new = ratio(r,c[:,None])*target[:,None]
    return Events(new,events.miss)


def proposal(p,valid,events):
    """Exact one-ray marginals after replacing the first-hit distribution.

    For an occupied class c at depth i, either (i,c) is the first hit,
    or an earlier surface hides i and the old categorical law still holds.
    The empty outcome also occurs if the first hit is farther or absent.
    """
    r = events.mass
    if valid.shape!=p.shape[:2] or r.shape!=p[:,:,:-1].shape or events.miss.shape!=(len(p),1):
        raise ValueError('Incorrect event support')
    a = r.sum(2)
    hidden = prefix(a)
    later = prefix(a.flip(1)).flip(1)+events.miss
    result = torch.cat([r,later[:,:,None]],2)+hidden[:,:,None]*p
    return torch.where(valid[:,:,None],result,p)


def unique(ids,active):
    """A ray intersects a convex cell in one contiguous interval."""
    if ids.shape!=active.shape or ids.ndim!=2 or active.dtype!=torch.bool:
        raise ValueError('Expected per-ray voxel visits')
    repeat = (ids[:,1:]==ids[:,:-1])&active[:,1:]&active[:,:-1]
    return active&~torch.nn.functional.pad(repeat,(1,0))


def deposit(proposals,ids,active,base):
    """Uniform convex mean of the valid single-ray proposals at each voxel."""
    if (proposals.shape[:2]!=ids.shape or ids.shape!=active.shape or base.ndim!=2 or
            base.shape[1]!=proposals.shape[-1]):
        raise ValueError('Incompatible voxel address space')
    use = torch.where(active.reshape(-1))[0]
    ix = ids.reshape(-1)[use]
    p = proposals.reshape(-1,base.size(1))[use]
    count = torch.zeros((len(base),1),device=p.device,dtype=p.dtype)
    count.index_add_(0,ix,p.new_ones((len(p),1)))
    out = torch.zeros_like(base).index_add_(0,ix,p)
    return torch.where(count>0,out/count.clamp_min(1),base),count
