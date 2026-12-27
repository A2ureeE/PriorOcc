"""Exact interventions at occupancy, group given occupancy, and class given group."""
from itertools import permutations

import torch

# Bits represent successive conditional probabilities in the factorization.
ARMS = ('off','presence','group','coarse','detail','skip_group','semantic','prior')


def parts(logits, shift, role):
    """Return the six hybrid posteriors and diagnostic endpoints in float32.

    Ratios use unnormalized tilted mass to avoid subtracting a rounded
    background probability from 1. The fallback affects zero-mass groups only.
    """
    if (logits.shape[-1]!=18 or shift.shape!=(*logits.shape[:-1],17)
            or role.shape!=(17,3) or role.dtype!=torch.float32):
        raise ValueError('Need 17 foreground categories and three roles')
    prob = logits.float().softmax(-1)
    p,empty = prob[...,:17],prob[...,17:]
    tilt = shift.float().exp()
    group = p @ role
    changed = (p*tilt) @ role
    a,b = group.sum(-1,keepdim=True),changed.sum(-1,keepdim=True)

    def ratio(x,y):
        return x/torch.where(y>0.,y,torch.ones_like(y)) + (y==0).to(x.dtype)

    within = ratio(changed,group) @ role.T
    support = ratio(b,a)
    scale = 1./(b+empty)
    presence = support*scale
    coarser = within/support
    detail = tilt/within
    return prob,scale,presence,coarser,detail


def mix(factors,index):
    if not 0<=index<8:
        raise ValueError('Unknown intervention')
    prob,scale,presence,coarser,detail = factors
    if index==0:
        return prob
    fg,bg = prob[...,:17],prob[...,17:]
    if index&1:
        fg,bg = fg*presence,bg*scale
    if index&2:
        fg = fg*coarser
    if index&4:
        fg = fg*detail
    return torch.cat((fg,bg),-1)


def decompose(values):
    """Average each component's effect over all six orders of enabling it."""
    if len(values)!=8:
        raise ValueError('All interventions are required')
    result = [0.,0.,0.]
    for order in permutations(range(3)):
        start = 0
        for bit in order:
            end = start|(1<<bit)
            result[bit] += (values[end]-values[start])/6.
            start = end
    return result
