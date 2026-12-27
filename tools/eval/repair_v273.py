"""Condition neighbouring image evidence on the class mass of the query.

Choose the neighbour by its physical support, as in the appearance control.
Couple its predicted class to the query class with maximum diagonal mass.
Keep the neighbour's visual feature only for the portion whose identity
survives. Reassign the rest to the query itself or to supporting donors.
No global or per-camera scores and no ray x depth x class tensor.
"""
from typing import NamedTuple
import torch
from tools.eval import companion_v263 as base

d = base.d
STYLE = ('blind','keep','donor','wrong','other','opposite','flat')


class Match(NamedTuple):
    posterior: torch.Tensor    # class given neighbour after reassignment
    kept: torch.Tensor         # probability of unchanged label per neighbour
    reference: torch.Tensor    # class mixture before reassignment
    shortfall: torch.Tensor    # conditional new class for unmatched labels


def condition(local,weight,target):
    """local [R,J,C], weight [R,J] with row sum one, target [R,C].

    For class c preserve min(target[c], reference[c]) then use the
    deficit law for any excess. Empty donor rows are handled in split.
    """
    if (target.ndim!=2 or weight.ndim!=2 or local.shape!=(*weight.shape,target.size(1))
            or len(target)!=len(weight)):
        raise ValueError('Unregistered reference mixture')
    h = torch.bmm(weight[:,None],local).squeeze(1)
    keep = d.divide(torch.minimum(h,target),h)
    fixed = local*keep[:,None]
    saved = fixed.sum(2).clamp(0.,1.)
    shortage = (target-h).clamp_min(0.)
    total = shortage.sum(1,keepdim=True)
    missing = torch.where(total>0.,d.divide(shortage,total),target)
    adjusted = fixed+(1.-saved[:,:,None])*missing[:,None]
    return Match(adjusted,saved,h,missing)


def split(w,q,x,view,style='keep'):
    """Return a low-rank joint allocation for the retained physical depths."""
    if (style not in STYLE or q.ndim!=2 or x.ndim!=2 or len(w)!=len(x) or len(x)!=len(q)
            or q.dtype!=x.dtype or w.dtype!=x.dtype or w.device!=x.device or x.device!=q.device):
        raise ValueError('Unregistered image evidence')
    ids,strength,far = d.relative(w,view)
    total = strength.sum(1,keepdim=True)
    center = torch.zeros_like(strength)
    center[:,4] = 1.
    weight = torch.where(total>0.,d.divide(strength,total),center)
    mass,shift = base.difference(weight,far)
    target = q
    if style=='wrong':
        n,h,k = view
        target = q.reshape(n,h,k,-1).roll(k//2,2).reshape_as(q)
    local = target[ids]
    correction = condition(local,weight,target)
    contrast = torch.bmm(shift[:,None],correction.posterior).squeeze(1)
    kept = correction.kept
    if style=='blind':
        kept = torch.ones_like(kept)
    elif style=='other':
        kept = 1.-kept
    elif style=='flat':
        kept = (kept*weight).sum(1,keepdim=True)
    coeff = shift*kept
    if style=='donor':
        # Give the replaced portion to actual donors of the missing class.
        # A class unsupported in the neighbourhood defaults to the query.
        support = d.local_prior(target,ids,strength)
        recipient = torch.bmm(support,correction.shortfall[:,:,None]).squeeze(2)
        coeff = coeff+recipient*(shift*(1.-kept)).sum(1,keepdim=True)
    visual = torch.bmm(coeff[:,None],x[ids]-x[:,None]).squeeze(1)
    delta = d.allocate(w,mass,'near' if style=='opposite' else 'far')
    return d.Split(w,target,delta,contrast,visual,mass)


def order(allocation,mode):
    if mode=='joint':
        return allocation
    if mode=='independent':
        amount = torch.zeros_like(allocation.amount)
    elif mode=='reverse':
        amount = d.allocate(allocation.weights,allocation.share,'near')
    else:
        raise ValueError('Unknown order')
    return allocation._replace(amount=amount)
