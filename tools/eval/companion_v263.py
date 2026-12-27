"""A joint measure on neighbor, class and depth with fixed ray budgets.

Choose a single neighbor as the source of both appearance and relative
ordering. Marginalizing it twice, individually for each property, loses
the conditional covariance of appearance and depth within a class.
"""
from typing import NamedTuple
import torch
from tools.eval import distribute_v259 as d

MODES = ('coupled','uncoupled','shuffle','blind','reverse','negate','within','matched','blindflip','blindnear')


class Pair(NamedTuple):
    allocation: d.Split
    neighbor: torch.Tensor
    affinity: torch.Tensor
    order: torch.Tensor
    conditional: torch.Tensor
    shift: torch.Tensor


def difference(weights,far):
    positive = weights*far
    negative = weights*(1.-far)
    high,low = (v.sum(1,keepdim=True) for v in (positive,negative))
    m = d.divide(high,high+low).clamp(0.,1.)
    change = d.divide(positive,high)-d.divide(negative,low)
    return m,torch.where((m>0.)&(m<1.),change,0.)


def pair(w,q,x,view,mode='coupled'):
    if mode not in MODES or q.shape[0]!=w.shape[0] or x.shape[0]!=w.shape[0]:
        raise ValueError('Unregistered evidence')
    ids,weight,b = d.relative(w,view)
    n,h,k = view
    if mode=='shuffle':
        q = q.reshape(n,h,k,-1).roll(k//2,2).reshape_as(q)
    if mode in ('blind','blindflip','blindnear'):
        # An uninformative class posterior recovers the old uncategorized solution.
        q = torch.full_like(q,1./q.size(1))
    alpha = d.local_prior(q,ids,weight)
    attributed = alpha*q[:,None]
    affinity = attributed.sum(2)
    conditional = d.divide(attributed,affinity[:,:,None])
    m,shift = difference(affinity,b)
    contrast = torch.bmm(shift[:,None],conditional).squeeze(1)
    uncoupled = torch.bmm(alpha,contrast[:,:,None]).squeeze(-1)
    base = x[ids]-x[:,None]
    gamma = torch.bmm(shift[:,None],base).squeeze(1)
    group = torch.bmm(uncoupled[:,None],base).squeeze(1)
    if mode=='uncoupled':
        gamma = group
    elif mode=='matched':
        gamma = group*d.divide(gamma.norm(dim=1,keepdim=True),group.norm(dim=1,keepdim=True))
    elif mode=='within':
        # Isolate within-class covariance. This is a signed intervention only.
        gamma = gamma-group
    elif mode in ('negate','blindflip'):
        gamma = -gamma
    amount = d.allocate(w,m,'near' if mode in ('reverse','blindnear') else 'far')
    return Pair(d.Split(w,q,amount,contrast,gamma,m),ids,affinity,b,conditional,shift)
