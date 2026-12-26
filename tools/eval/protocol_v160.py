"""Keep the *existing* within-vehicle logit gradient while using a coarse teacher.

Project only the eligible component. The base class/depth losses, student,
temporal head and inference remain unchanged. Optional observer runs on the
training branch of the local CPU check only.
"""
import torch
from tools.eval import protocol_v148 as prior


rays = prior.rays
ARMS = dict(protect=3)
SOURCES = (prior,rays,rays.city)
attach = prior.attach
VEHICLE = (3,4,10)


def allowed(x):
    """Orthogonal projection onto the teacher's permitted score subspace."""
    valid = x.new_zeros(17)
    valid[rays.city.SHARED] = 1
    x = x*valid
    centered = x-valid*(x.sum(1,keepdim=True)/len(rays.city.SHARED))
    centered[:,VEHICLE] = centered[:,VEHICLE].mean(1,keepdim=True)
    return centered


def protect(q,grad,pixels,targets):
    if (q.shape!=grad.shape or q.ndim!=2 or q.size(1)!=17 or pixels.shape!=(len(q),)
            or targets.ndim!=2 or targets.size(1)!=17):
        raise ValueError('Expect accepted 17-class sites with aligned pixels')
    teacher = targets[pixels]
    valid = q.new_zeros(17)
    valid[rays.city.SHARED] = 1
    center = ((q*teacher*valid).sum(1,keepdim=True)
              /(q*valid).sum(1,keepdim=True).clamp_min(1.e-20))
    d = allowed(q*valid*(center-teacher))
    target = allowed(rays.tangent(q,grad))
    gd = (target*d).sum(1,keepdim=True)
    dd = d.square().sum(1,keepdim=True)
    gg = target.square().sum(1,keepdim=True)
    # The correction has to be representable through the existing softmax.
    # Skip a site if a required class underflows or its reciprocal overflows.
    eps = torch.finfo(q.dtype).tiny
    supported = ((q>=eps)|(valid==0)).all(1,keepdim=True)
    accept = (gd>0)&(dd>1.e-16)&supported
    a = teacher.amax(1,keepdim=True)*gd.clamp_min(0.)/dd.clamp_min(1.e-16)
    scale = (gg/(gg+a*(2*gd+a*dd)).clamp_min(torch.finfo(gg.dtype).tiny)).sqrt()
    # A zero confidence teacher has zero influence, even for subnormal g.
    delta = (scale-1)*target + scale*a*d
    amended = grad+delta/q.clamp_min(eps)
    return torch.where(accept & torch.isfinite(amended).all(1,keepdim=True),amended,grad)


class Feedback(prior.rays.Feedback):
    observe = None

    def __call__(self,q,mass,pixel,count,column,ncol):
        if not q.requires_grad:
            return q
        if count!=len(self.targets) or self.live:
            raise ValueError('Expected exactly one current view batch')
        self.live = len(q)
        probs = q.detach()
        def correction(g):
            revised = protect(probs,g,pixel,self.targets)
            if self.observe is not None:
                old = rays.task_gradient(probs,g,pixel,self.targets,False)
                self.observe(probs,g,old,revised)
            return revised
        q.register_hook(correction)
        return q


class Student(prior.train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Unexpected teacher intervention')
        self.monitor = None

    def train_step(self,data,optimizer=None,**kwargs):
        if (not self.training or self.projector.split!='train'
                or getattr(self.spatial,'live_transform',None) is not None):
            raise ValueError('Requires a training-only unmodified student')
        table = torch.cat([self.projector.maps[t] for t in data['token']]).to(self.weights.device)
        hook = Feedback(table,'local')
        hook.observe = self.monitor
        self.spatial.live_transform = hook
        try:
            result = super().train_step(data,optimizer,**kwargs)
            if not hook.live:
                raise ValueError('Expected live depth sites')
            result['log_vars']['live_sites'] = hook.live/len(data['token'])
            return result
        finally:
            self.spatial.live_transform = None
