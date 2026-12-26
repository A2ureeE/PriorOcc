"""Protect visible foreground and separate teaching *where* from *how much*.

For the balance arms, the detached gains trim each camera's larger total
gradient sign to the smaller one. Thus each channel has zero net *direct*
logit gradient within that camera. This leaves the bias unconstrained by the
teacher. It does not impose a constraint on updated parameters or predictions.
"""
import torch
import torch.nn.functional as F

from tools.eval import city_supervision as cs

MODES = ('guard','balance','both','shift')


def loss(logits, q, surface, mode):
    if mode not in MODES:
        raise ValueError('Expected a foreground transfer policy')
    if (logits.ndim!=4 or logits.shape!=surface.shape or logits.size(1)!=17
            or q.shape!=(len(logits),19,*logits.shape[2:])):
        raise ValueError('Expected aligned student, Cityscapes and surface cells')
    q = q.detach().float()
    if mode=='shift':
        if len(q)%6:
            raise ValueError('Expected six camera views per scene')
        q = q.reshape(-1,6,*q.shape[1:]).roll(1,1).reshape_as(q)
    pos,neg = q[:,cs.CITY_MOVABLE].sum(1),q[:,cs.CITY_STATIC].sum(1)
    return paired_loss(logits, pos, neg, surface, protect=mode!='balance', balance=mode!='guard')


def from_counts(logits,counts,surface,mode):
    """Same supervision as the 19-way offline teacher, in two count maps."""
    if (mode not in MODES or counts.dtype!=torch.int16 or logits.shape!=surface.shape or
            logits.ndim!=4 or logits.size(1)!=17 or len(logits)%6 or
            counts.shape!=(len(logits),2,*logits.shape[2:])):
        raise ValueError('Expected the two packed teacher count maps per view')
    # The decoder validates the triangular support before transferring to CUDA.
    if mode=='shift':
        counts = counts.reshape(-1,6,*counts.shape[1:]).roll(1,1).reshape_as(counts)
    pos,neg = (counts.float()/256.).unbind(1)
    return paired_loss(logits,pos,neg,surface,protect=mode!='balance',balance=mode!='guard')


def paired_loss(logits, pos, neg, surface, *, protect, balance):
    """Reuse exactly the foreground rule for targets with no outside teacher."""
    margin = cs.group_margin(logits)
    with torch.no_grad():
        grad = (pos+neg)*torch.sigmoid(margin.float())-pos
        # Downward foreground updates have positive dL/dmargin.
        if protect:
            protected = surface[:,cs.DYNAMIC].sum(1)>0
            keep = ~(protected & (grad>0))
        else:
            keep = torch.ones_like(grad,dtype=torch.bool)
        scale = keep.float()
        if balance:
            g = grad*scale
            more = g.clamp_min(0).sum((1,2),keepdim=True)
            less = (-g).clamp_min(0).sum((1,2),keepdim=True)
            budget = torch.minimum(more,less)
            scale *= budget/torch.where(grad>0,more,less).clamp_min(1.e-12)
    return ((pos*F.softplus(-margin)+neg*F.softplus(margin))*scale).mean()
