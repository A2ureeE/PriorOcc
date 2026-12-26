"""Teacher-free controls for the view-shift outcome in v10.9.

All supervision comes from the original visible occupancy surface. The rank
arm compares foreground and background within one camera. Its loss sums
over all possible pairs in log space without materializing pairs.
"""
import torch
import torch.nn.functional as F

from tools.eval import city_supervision as cs
from tools.eval import foreground_transfer as ft

MODES = ('map', 'mean', 'other', 'rank')


def log_average(score, weight):
    """A defined result and zero gradient for an empty support."""
    total = weight.sum((1,2))
    log_weight = weight.clamp_min(1.e-30).log().masked_fill(weight<=0, -torch.inf)
    values = score + log_weight
    safe = torch.where((total>0)[:,None,None],values,torch.zeros_like(values))
    value = torch.logsumexp(safe.flatten(1),1)-total.clamp_min(1.e-30).log()
    return torch.where(total>0,value,torch.zeros_like(value)),total


def ranking(margin, positive, negative):
    """log(1 + E_pos exp(-m) E_neg exp(m)), with view-level support weights.

    Positive examples carry visible foreground fractions. A mixed cell may
    contribute as foreground only, so the same cell never ranks against itself.
    Every direct increase has a matching decrease in the same image.
    """
    pos,npos = log_average(-margin,positive)
    neg,nneg = log_average(margin,negative.masked_fill(positive>0,0.))
    budget = torch.minimum(npos,nneg)/margin[0].numel()
    return (F.softplus(pos+neg)*budget).mean()


def loss(logits, surface, mode):
    if mode not in MODES or logits.shape!=surface.shape or logits.ndim!=4 or logits.size(1)!=17:
        raise ValueError('Expected aligned visible fractions and a teacher-free policy')
    q = surface.detach().float()
    if mode=='other':
        if len(q)%6:
            raise ValueError('Expected six views per scene')
        q = q.reshape(-1,6,*q.shape[1:]).roll(1,1).reshape_as(q)
    pos = q[:,cs.DYNAMIC].sum(1)
    total = q.sum(1)
    if mode=='mean':
        # Match exact positive and negative mass within each labelled view,
        # but remove the positive foreground's spatial assignment.
        pos = total*pos.sum((1,2),keepdim=True)/total.sum((1,2),keepdim=True).clamp_min(1.e-12)
    neg = (total-pos).clamp_min(0.)
    if mode=='rank':
        return ranking(cs.group_margin(logits),pos,neg)
    return ft.paired_loss(logits,pos,neg,surface,protect=True,balance=True)
