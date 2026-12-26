"""Train-only agreement with a segmented ray at the accepted class/depth sites.

Change the direction of an existing gradient. Do not inject a teacher into
the forward pass, assign every depth a 2D label, or change inference.
"""
import torch

from tools.eval import city_supervision as city


MODES = ('local','ray','shift')


def categories(soft):
    if soft.shape!=(6,19,32,88):
        raise ValueError('Expected the ordered Cityscapes camera grids')
    q = city.distribution(soft)
    out = q.new_zeros(6,17,16,44)
    for i,j in city.TABLE.items():
        if j!=255:
            out[:,j] += q[:,i]
    # Bus, car and truck receive the same compatibility, even when only
    # one teacher vehicle category is present. No bus/car/truck ranking.
    out[:,(3,4,10)] = out[:,(3,4,10)].sum(1,keepdim=True)
    return out


def support(table,mode):
    if mode not in MODES or table.shape[1:]!=(17,16,44) or len(table)%6:
        raise ValueError('Missing ray supervision')
    if mode=='shift':
        table = table.roll(22,3)
    return table.permute(0,2,3,1).reshape(-1,17).contiguous()


def tangent(q,field):
    """Gradient of a probability-space linear form in local score coordinates."""
    return q*(field-(q*field).sum(-1,keepdim=True))


def task_gradient(q,grad,pixels,targets,shared=False):
    """Tilt only where the teacher agrees with the task, preserving L2 norm.

    d=q*(mu-t) on supported classes, zero elsewhere. mu is the conditional
    expectation of teacher compatibility. Thus d sums to zero and has the
    same sign convention as a training gradient from a negative match.
    """
    if (q.ndim!=2 or q.size(1)!=17 or q.shape!=grad.shape
            or pixels.shape!=(len(q),) or targets.ndim!=2 or targets.size(1)!=17):
        raise ValueError('Inconsistent sparse ray table')
    teacher = targets[pixels]
    valid = q.new_zeros(17)
    valid[city.SHARED] = 1.
    mass = (q*valid).sum(-1,keepdim=True)
    center = (q*teacher*valid).sum(-1,keepdim=True)/mass.clamp_min(1.e-20)
    field = valid*(center-teacher)
    d = q*field
    g = tangent(q,grad)
    def aggregate(x):
        if not shared:
            return x
        return x.new_zeros(len(targets),x.size(1)).index_add_(0,pixels,x)[pixels]
    gg,dd,gd = aggregate(torch.stack((g.square().sum(1),d.square().sum(1),
                                      (g*d).sum(1)),1)).unbind(1)
    confidence = teacher.amax(1)
    coeff = torch.where(dd>1.e-16,confidence*gd.clamp_min(0.)/dd.clamp_min(1.e-16),0.)
    # ||g+a*d||^2 = ||g||^2 + 2a<g,d> + a^2||d||^2.
    add = coeff*(2*gd+coeff*dd)
    scale = torch.where(add>0,(gg/(gg+add).clamp_min(1.e-30)).sqrt(),1.)
    # Feed through the existing softmax. Its derivative turns 'field' into d.
    return scale[:,None]*(grad+coeff[:,None]*field)


class Feedback:
    """Install only for this training call. Hook holds the aligned teacher."""
    def __init__(self,table,mode):
        self.targets = support(table.detach(),mode)
        self.shared = mode=='ray'
        self.live = 0

    def __call__(self,q,mass,pixel,count,column,ncol):
        if not q.requires_grad:
            return q
        if count!=len(self.targets) or self.live:
            raise ValueError('Expected precisely one current frame batch')
        self.live = len(q)
        probs = q.detach()
        q.register_hook(lambda g:task_gradient(probs,g,pixel,self.targets,self.shared))
        return q
