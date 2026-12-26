"""Forward teacher response model, fitted out of scene on the training split.

Do not invert Cityscapes labels into occupancy targets. Predict which mixture
the external teacher would have observed given a student's class hypothesis.
The model, teacher and tables are absent from deployment.
"""
import torch

from tools.eval import city_supervision as cs
from tools.eval import foreground_transfer as guard

MODES = ('joint','within','wrong','expected')
GROUPS = (cs.DYNAMIC,tuple(i for i in range(17) if i not in cs.DYNAMIC))


def matrix(x):
    return x.permute(0,2,3,1).flatten(0,2)


@torch.no_grad()
def co_counts(surface,teacher):
    if (surface.ndim!=4 or surface.size(1)!=17 or teacher.shape!=(
            len(surface),19,*surface.shape[-2:])):
        raise ValueError('Expected matched occupancy and teacher probability maps')
    return matrix(surface).double().T @ matrix(teacher).double()


@torch.no_grad()
def response(counts):
    """A multinomial per occupancy category. One pooled pseudo-cell per row."""
    if counts.shape!=(17,19) or (counts<0).any() or not torch.isfinite(counts).all():
        raise ValueError('Expected a non-negative 17 by 19 support matrix')
    prior = counts.sum(0)+.5
    prior = prior/prior.sum()
    return ((counts+prior)/(counts.sum(1,keepdim=True)+1.)).float()


@torch.no_grad()
def excluding_scene(by_scene):
    if len(by_scene)<2:
        raise ValueError('Cross fitting requires distinct scenes')
    return {s:response(sum(m for other,m in by_scene.items() if other!=s)) for s in by_scene}


@torch.no_grad()
def fit(targets,city,scenes):
    """Only the supplied training indices can enter a table."""
    if set(targets)!=set(city):
        raise ValueError('The training supports and teacher inputs must match exactly')
    hist = {}
    for i,surface in targets.items():
        q = cs.distribution(city[i][0])
        scene = scenes[i]
        hist[scene] = hist.get(scene,0) + co_counts(surface,q)
    return excluding_scene(hist)


def predict(logits,table,indices):
    p = logits[:,indices].softmax(1)
    return p @ table[list(indices)]


def observed(logits,teacher,surface,table,mode):
    """Expected log likelihood of the offline labels, given the student's prior.

    Within-group models never directly supervise the foreground/background
    choice. A constant offset to a group's logits leaves this term unchanged.
    The expected control keeps a per-class response but removes the individual
    image observation. The wrong control retains the camera and row histogram.
    """
    if (mode not in MODES or table.shape!=(17,19) or logits.ndim!=4 or
            surface.shape!=logits.shape or logits.size(1)!=17 or
            teacher.shape!=(len(logits),19,*logits.shape[-2:])):
        raise ValueError('Mismatched observation model or geometry')
    t = table.detach().float()
    q = teacher.detach().float()
    if mode=='wrong':
        q = q.roll(q.shape[-1]//2,-1)
    y = matrix(surface.detach().float())
    q = matrix(q)
    z = matrix(logits.float())
    terms = []
    for ids in ((tuple(range(17)),) if mode=='joint' else GROUPS):
        likelihood = predict(z,t,ids)
        mass = y[:,ids].sum(1)
        if mode=='expected':
            target = y[:,ids] @ t[list(ids)]
        else:
            target = q*mass[:,None]
        terms.append(-(target*likelihood.clamp_min(1.e-12).log()).sum(1))
    return sum(terms).mean()


def loss(logits,q,surface,table,mode):
    # In every arm the same *aligned* foreground teacher and original 17-class
    # surface CE remain active. Interventions affect the additional signal only.
    original = guard.loss(logits,q,surface,'both')
    return original + observed(logits,q,surface,table,mode)
