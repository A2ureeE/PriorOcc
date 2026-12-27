"""Coarsen a predicted ray without dropping the centre of mass of either role.

Ordered equal-mass intervals are integrated by their first moments. Each
centroid is deposited on the bracketing original depth samples, with linear
weights. Ordering, total mass and the expected 3D location are respected.
No predicted image features are used at invalid depth addresses.
"""
from typing import NamedTuple
import torch
from tools.eval import ownership_v221 as o


class Rule(NamedTuple):
    mass: torch.Tensor
    mobile: torch.Tensor
    slots: torch.Tensor


def count_by_spread(mobile,background,k):
    """Allocate a fixed slot budget by the cube root of unnormalized variance."""
    if k<2 or background.shape!=mobile.shape or mobile.ndim!=2:
        raise ValueError('Need two compatible distributions and a positive role budget')
    x = torch.arange(mobile.size(1),device=mobile.device,dtype=mobile.dtype)
    def spread(w):
        avg = (w*x).sum(1,keepdim=True)/w.sum(1,keepdim=True).clamp_min(1.e-20)
        return (w*(x-avg).square()).sum(1,keepdim=True).clamp_min(0.).pow(1./3.)
    a,b = spread(mobile),spread(background)
    split = torch.where(a+b>0.,a/(a+b).clamp_min(1.e-20),.5)
    share = (split*k).round().long().clamp(1,k-1)
    share = torch.where(mobile.sum(1,keepdim=True)==0,0,share)
    return torch.where(background.sum(1,keepdim=True)==0,k,share).detach()


def integrate(weights,slots,k):
    """Vectorized barycentric compression. A dead ray emits no evidence."""
    if (weights.ndim!=2 or weights.size(1)<1 or slots.shape!=(len(weights),1)
            or slots.dtype!=torch.long or not weights.is_floating_point() or k<1):
        raise ValueError('Expected row masses and integer counts')
    w = weights if weights.dtype==torch.float64 else weights.float()
    n,d = w.shape
    index = torch.arange(d,device=w.device)
    x = index.to(w.dtype)
    cdf = w.cumsum(1)
    moment = (w*x).cumsum(1)
    j = torch.arange(1,k+1,device=w.device)[None]
    # Exclusive interval endpoints in cumulative mass. Set all inactive
    # endpoints exactly to the total to prevent a round-off tail.
    unit = cdf[:,-1:]/slots.clamp_min(1)
    end = torch.where(j<slots,j*unit,cdf[:,-1:])
    at = torch.searchsorted(cdf.contiguous(),end.contiguous(),right=False).clamp_max(d-1)
    integral = moment.gather(1,at)-(cdf.gather(1,at)-end)*at
    amount = torch.diff(end,dim=1,prepend=end.new_zeros(n,1))*(j<=slots)
    full = torch.diff(integral,dim=1,prepend=end.new_zeros(n,1))
    mu = (full/torch.where(amount>0,amount,torch.ones_like(amount))).clamp(0,d-1)
    # Bracket using positive atoms, including supports with holes and ties.
    left = torch.where(w>0,index,-1).cummax(1).values.gather(1,mu.floor().long())
    right = torch.where(w>0,index,d).flip(1).cummin(1).values.flip(1).gather(1,mu.ceil().long())
    lo = torch.where(left<0,right,left).clamp(0,d-1)
    hi = torch.where(right>=d,lo,right)
    frac = ((mu-lo)/(hi-lo).clamp_min(1)).clamp(0.,1.)
    result = torch.zeros_like(w).scatter_add(1,lo,amount*(1.-frac))
    return result.scatter_add(1,hi,amount*frac)


def coarsen(plan,k,mode):
    if k<2 or mode not in ('peaks','plain','balanced','spread','inverse'):
        raise ValueError('Wrong representation or budget')
    w = plan.mass
    single = torch.full((len(w),1),k,dtype=torch.long,device=w.device)
    if mode=='peaks':
        idx = w.topk(min(k,w.size(1)),1).indices
        v = torch.zeros_like(w).scatter(1,idx,w.gather(1,idx))
        v = v*(w.sum(1,keepdim=True)/v.sum(1,keepdim=True).clamp_min(1.e-20))
        return Rule(v,v*plan.share,single)
    if mode=='plain':
        v = integrate(w,single,k)
        return Rule(v,v*plan.share,single)
    m = plan.mobile.clamp_min(0.).minimum(w)
    b = w-m
    slots = count_by_spread(m,b,k)
    if mode=='balanced':
        slots = torch.full_like(slots,k//2)
    elif mode=='inverse':
        # Swap the nondegenerate allocation while retaining feasible support.
        slots = torch.where((slots>0)&(slots<k),k-slots,slots)
    a = integrate(m,slots,k)
    c = integrate(b,k-slots,k)
    return Rule(a+c,a,slots)


def moments(w):
    d = torch.arange(w.size(1),device=w.device,dtype=w.dtype)
    return torch.stack([w.sum(1),(w*d).sum(1)],1)
