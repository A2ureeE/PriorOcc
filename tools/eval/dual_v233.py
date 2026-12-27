"""Per-ray common descent in the metric induced by class-preserving vote swaps.

A depth vote belongs partly to a movable surface and partly to its remaining
context. Each part trades weight only with itself. As long as priorities
stay in [0,1] both new parts remain nonnegative. A training-time teacher
can derive priorities from a current loss and an independent forecast loss.
The student needs only a bounded per-depth score at deployment.
"""
from typing import NamedTuple
import torch


class Roles(NamedTuple):
    mobile: torch.Tensor
    background: torch.Tensor

    @property
    def total(self):
        return self.mobile+self.background


class Target(NamedTuple):
    priority: torch.Tensor
    alpha: torch.Tensor
    norm2: torch.Tensor
    cosine: torch.Tensor
    change_now: torch.Tensor
    change_future: torch.Tensor


def split(w,mobile):
    if w.shape!=mobile.shape or w.ndim!=2 or not w.is_floating_point():
        raise ValueError('Need aligned ray-depth tables')
    m = torch.minimum(mobile.clamp_min(0.),w)
    return Roles(m,w-m)


def center(w,x):
    total = w.sum(-1,keepdim=True)
    expectation = (w*x).sum(-1,keepdim=True)/torch.where(total>0,total,torch.ones_like(total))
    return x-expectation


def metric(roles,x):
    """Apply diag(p) - m m^T/M - b b^T/B without constructing a D x D matrix."""
    if roles.mobile.shape!=x.shape:
        raise ValueError('One score per depth required')
    return sum(g*center(g,x) for g in roles)


def inner(roles,x,y):
    return sum((g*center(g,x)*center(g,y)).sum(-1,keepdim=True) for g in roles)


def exchange(roles,priority):
    if roles.mobile.shape!=priority.shape:
        raise ValueError('One priority per depth required')
    return Roles(*(g*(1.+center(g,priority)) for g in roles))


def unit_priority(x,active):
    """Lower task cost earns priority. Masked sites do not limit the step."""
    live = active.any(1,keepdim=True)
    upper = x.masked_fill(~active,-torch.inf).amax(1,keepdim=True).masked_fill(~live,0.)
    lower = x.masked_fill(~active,torch.inf).amin(1,keepdim=True).masked_fill(~live,0.)
    spread = upper-lower
    return torch.where(active&(spread>0.),(upper-x)/torch.where(spread>0.,spread,1.),.5).clamp(0.,1.)


def teacher(roles,now,future,mode='common'):
    """Min-norm point of the two gradients' segment, in each ray metric.

    This gives a first-order statement at the frozen reference only. It
    does not guarantee finite-step or learned-student improvement.
    """
    if (now.shape!=future.shape or now.shape!=roles.mobile.shape or
            mode not in ('common','now','future','mean','balanced')):
        raise ValueError('Unexpected objectives')
    q00 = inner(roles,now,now)
    q01 = inner(roles,now,future)
    q11 = inner(roles,future,future)
    diff = inner(roles,now-future,now-future)
    alpha = torch.where(diff>0.,(q11-q01)/torch.where(diff>0.,diff,1.),.5).clamp(0.,1.)
    if mode=='balanced':
        norm = q00.sqrt()+q11.sqrt()
        alpha = torch.where(norm>0.,q11.sqrt()/torch.where(norm>0.,norm,1.),.5)
    elif mode!='common':
        alpha = torch.full_like(alpha,dict(now=1.,future=0.,mean=.5)[mode])
    g = alpha*now+(1.-alpha)*future
    norm2 = inner(roles,g,g)
    cosine = q01/torch.where(q00*q11>0.,q00.sqrt()*q11.sqrt(),1.)
    # A vanishing projection cannot identify a direction. Do not magnify
    # cancellation noise in a pair of exactly opposing objectives.
    null = norm2 <= (q00+q11)*((64.*torch.finfo(g.dtype).eps)**2)
    raw = unit_priority(g,roles.total>0)
    u = torch.where(null,torch.full_like(g,.5),raw)
    return Target(u,alpha,norm2,cosine,inner(roles,now,u),inner(roles,future,u))
