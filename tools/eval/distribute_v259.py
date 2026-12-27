"""Split a mixed camera feature without changing the original depth budget.

Build an appearance and relative ordering for each class using ONLY nearby
pixels of the same current view. The intermediate class-by-channel array is
not constructed at inference. A local mixture identity reduces all terms
to one additional per-ray vector and one scalar per depth.
"""
from typing import NamedTuple
import torch


class Split(NamedTuple):
    weights: torch.Tensor        # p(d), masked, unnormalized
    classes: torch.Tensor        # q(c) for the central ray
    amount: torch.Tensor         # far(d) - p(d) * P(far)
    contrast: torch.Tensor       # q(c | far) - q(c | near)
    vector: torch.Tensor         # feature(far) - feature(near)
    share: torch.Tensor          # P(far)

    def joint(self,ray,index):
        return (self.weights[ray,index,None]*self.classes[ray]
                + self.amount[ray,index,None]*self.contrast[ray])


def adjacent(n,h,w,device):
    """Reflect no pixels across image or camera borders. Index zero is valid."""
    grid = torch.arange(n*h*w,device=device).reshape(n,h,w)
    halo = torch.nn.functional.pad(grid,(1,1,1,1),value=-1)
    raw = halo.unfold(1,3,1).unfold(2,3,1).reshape(-1,9)
    return raw.clamp_min(0),raw>=0


def divide(x,total):
    return x/torch.where(total>0.,total,torch.ones_like(total))


def cumrank(p):
    """Half credit for ties; zero-mean under one nonempty normalized ray."""
    return (p.cumsum(1)-.5*p).clamp(0.,1.)


def allocate(w,m,style):
    """Far mass from an ordered coupling. Shape of m is [rays,1]."""
    if style=='none':
        return torch.zeros_like(w)
    total = w.sum(1,keepdim=True)
    if style=='linear':
        # Under this half-rank construction both endpoints are bounded.
        score = cumrank(divide(w,total))*2.-1.
        return w*score*torch.minimum(m,1.-m)
    if style not in ('far','near'):
        raise ValueError('Unsupported order')
    u = w.flip(1) if style=='far' else w
    before = torch.nn.functional.pad(u[:,:-1].cumsum(1),(1,0))
    fractional = torch.minimum(u,(m*total-before).clamp_min(0.))
    if style=='far':
        fractional = fractional.flip(1)
    frac = fractional-w*m
    return torch.where((m>0.)&(m<1.),frac,0.)


def relative(w,view):
    """Pr(d_neighbor > d_center) + 0.5 Pr(equal), conditioned on support."""
    n,h,k = view
    if w.ndim!=2 or len(w)!=n*h*k:
        raise ValueError('The grouping must match the images')
    ids,inside = adjacent(n,h,k,w.device)
    mass = w.sum(1,keepdim=True)
    prob = divide(w,mass)
    rank = cumrank(prob)
    score = torch.bmm(prob[ids],rank[:,:,None]).squeeze(-1)
    reliability = mass[:,0][ids]*inside
    return ids,reliability,score.clamp(0.,1.)


def local_prior(q,ids,weight):
    """Conditional neighbor probabilities for all original classes."""
    votes = weight[:,:,None]*q[ids]
    total = votes.sum(1,keepdim=True)
    # When all neighbors lack evidence for class c, its appearance is
    # anchored to the query itself. The center is never a padding address.
    return torch.where(total>0.,divide(votes,total),torch.zeros_like(votes).index_fill(
        1,torch.tensor([4],device=q.device),1.))


def split(w,q,x,view,style='far',cue='semantic',prior=None):
    """Local image-guided allocation with a geometry-only control.

    Semantic: random variable "class" is the common cause of the selected
    feature source and relative-depth evidence. Appearance: select one
    neighboring pixel directly; it contributes both its order and feature.
    """
    if (w.ndim!=2 or q.ndim!=2 or x.ndim!=2 or len(w)!=len(q) or len(q)!=len(x)
            or w.device!=q.device or w.device!=x.device or q.dtype!=w.dtype or x.dtype!=w.dtype):
        raise ValueError('Expected aligned rays, semantic probabilities and visual features')
    ids,weight,b = relative(w,view)
    if cue=='appearance':
        affinity = divide(weight,weight.sum(1,keepdim=True))
        m = (affinity*b).sum(1,keepdim=True).clamp(0.,1.)
        change = divide(affinity*b,m)-divide(affinity*(1.-b),1.-m)
        contrast = torch.zeros_like(q)
    else:
        if cue not in ('semantic','shuffle','role'):
            raise ValueError('Unknown comparison')
        category = q
        if cue=='shuffle':
            n,h,k = view
            category = q.reshape(n,h,k,-1).roll(k//2,2).reshape_as(q)
        alpha = local_prior(category,ids,weight)
        if cue=='role':
            if prior is None or prior.shape!=q.shape:
                raise ValueError('Need a two-group label for each class')
            far = prior
        else:
            far = torch.bmm(b[:,None],alpha).squeeze(1).clamp(0.,1.)
        # Compute each denominator directly, including the small side.
        upper = category*far
        lower = category*(1.-far)
        top = upper.sum(1,keepdim=True)
        bottom = lower.sum(1,keepdim=True)
        m = divide(top,top+bottom).clamp(0.,1.)
        contrast = divide(upper,top)-divide(lower,bottom)
        change = torch.bmm(alpha,contrast[:,:,None]).squeeze(-1)
    change = torch.where((m>0.)&(m<1.),change,0.)
    # Subtract x before averaging for a stable zero when all the features agree.
    gamma = torch.bmm(change[:,None],x[ids]-x[:,None]).squeeze(1)
    return Split(w,category if cue=='shuffle' else q,allocate(w,m,style),contrast,gamma,m)


def directed(w,q,x,view,share_delta,class_delta):
    """Reuse an existing foreground/background depth allocation in a matched control."""
    if share_delta.shape!=w.shape or class_delta.shape!=q.shape:
        raise ValueError('Different semantic order')
    ids,inside = adjacent(*view,w.device)
    weights = w.sum(1)[ids]*inside
    alpha = local_prior(q,ids,weights)
    coeff = torch.bmm(alpha,class_delta[:,:,None]).squeeze(-1)
    vec = torch.bmm(coeff[:,None],x[ids]-x[:,None]).squeeze(1)
    return share_delta,vec
