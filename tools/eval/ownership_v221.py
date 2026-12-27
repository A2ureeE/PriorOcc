"""Assign visual evidence to movable surfaces and background before 3D pooling.

The one-dimensional coupling is analytic. No [rays,depths,classes] tensor
is needed for prediction. A motion model can use exactly the same source
and background masses as the spatial classifier.
"""
from typing import NamedTuple
import torch


MOVABLE = (2,3,4,5,6,7,9,10)
MODES = ('independent','paired','reverse','symmetric','opposite')


class Plan(NamedTuple):
    mass: torch.Tensor       # retained per-depth weights [ray, depth]
    mobile: torch.Tensor     # part of each weight owned by a movable class
    classes: torch.Tensor    # original per-ray conditional class distribution
    share: torch.Tensor      # fraction owned by the movable classes [ray, 1]
    contrast: torch.Tensor   # p(c | mobile) - p(c | background) [ray, class]
    delta: torch.Tensor      # mobile - mass * share, zero sum per retained ray

    def joint(self,ray,depth):
        """Unnormalised class masses for selected pairs, including dead sites."""
        if ray.shape!=depth.shape:
            raise ValueError('Paired sites only')
        w = self.mass[ray,depth,None]
        return w*self.classes[ray]+self.delta[ray,depth,None]*self.contrast[ray]


def capacity(average,share):
    """Largest feasible positive scaling if the source score varies from 0 to 1."""
    # Select before dividing. This also keeps the derivative of the unselected
    # ratio finite for all-zero and all-one foreground probability.
    low = share <= average
    num = torch.where(low,share,1.-share)
    den = torch.where(low,average,1.-average)
    return num / torch.where(den>0.,den,torch.ones_like(den))


def assign(weights,active,score,logits,mode='paired'):
    """Allocate a fixed movable fraction across the retained depths on each ray.

    'score' is a probability of a movable surface at each depth. Project it
    onto the ray's predicted marginal with the steepest feasible affine map
    safe for every input in [0,1]. For a binary depth partition the result
    equals the upper Frechet coupling. Reversing the score gives the lower
    bound for that binary partition. Symmetric controls move equal mass.
    """
    if (weights.ndim!=2 or active.shape!=weights.shape or active.dtype!=torch.bool
            or score.shape!=weights.shape or logits.shape!=(len(weights),17)
            or mode not in MODES or not weights.is_floating_point()):
        raise ValueError('Expected aligned flat ray tables')
    dtype = torch.float64 if weights.dtype==torch.float64 else torch.float32
    mass = weights.to(dtype)*active
    z = logits.to(dtype)
    group = torch.arange(17,device=z.device)
    mobile = ((group>=2)&(group<=7))|(group==9)|(group==10)
    q = z.softmax(-1)
    pos = z.masked_fill(~mobile,-torch.inf).softmax(-1)
    neg = z.masked_fill(mobile,-torch.inf).softmax(-1)
    share = (q*mobile).sum(1,keepdim=True).clamp(0.,1.)
    u = score.to(dtype)
    normalizer = mass.sum(1,keepdim=True)
    normalizer = torch.where(normalizer>0.,normalizer,torch.ones_like(normalizer))
    average = ((mass*u).sum(1,keepdim=True)/normalizer).clamp(0.,1.)
    # Endpoints with all scores equal need no change. Avoid unstable inverses.
    center = u-average
    plus = capacity(average,share)
    minus = capacity(1.-average,share)
    if mode in ('symmetric','opposite'):
        plus = minus = torch.minimum(plus,minus)
    if mode=='independent':
        scale = torch.zeros_like(share)
    elif mode in ('reverse','opposite'):
        scale = -minus
    else:
        scale = plus
    delta = mass*center*scale
    return Plan(mass,mass*share+delta,q,share,pos-neg,delta)


def flatten(x):
    return x.permute(0,2,3,1).reshape(-1,x.size(1))


def images(rows,shape):
    n,_,h,w = shape
    return rows.reshape(n,h,w,-1).permute(0,3,1,2).contiguous()


def factorize(depth,valid,source,semantic,mode='paired'):
    if (depth.ndim!=4 or valid.shape!=depth.shape or source.shape!=depth.shape
            or semantic.shape!=(len(depth),17,depth.size(2),depth.size(3))):
        raise ValueError('Expected a depth table and a pre-lift classifier on matching image cells')
    return assign(flatten(depth),flatten(valid),flatten(source),flatten(semantic),mode)


def reduce_roles(plan,sites):
    """Per-column masses for temporal proposals, in the XY label convention."""
    if len(plan.mass)!=sites.rays:
        raise ValueError('Depth table and coordinates differ')
    # The depth index of a column contribution is in camera-major D,H,W order.
    width = plan.mass.size(1)
    pixels = sites.rays//(sites.batches*6)
    d = (sites.depth//pixels)%width
    m = plan.mobile[sites.ray,d]
    a = plan.mass[sites.ray,d]
    output = a.new_zeros((sites.batches*40000,2))
    output.index_add_(0,sites.column,torch.stack([m,a-m],1))
    return output.view(sites.batches,200,200,2).transpose(1,2)
