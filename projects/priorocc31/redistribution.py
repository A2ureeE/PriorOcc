"""A per-observation semantic tilt with a single class-mass normalization."""
import torch
from torch.nn import functional as F


def parent_mass(logits):
    if logits.shape!=(200,200,16,18):
        raise ValueError('Expected the native XYZ semantic grid')
    p = logits.float().softmax(-1)
    return p.view(100,2,100,2,8,2,18).sum((1,3,5)).reshape(-1,18)[:,:17]


def reallocate(parent,score,covered):
    """Enforce the column sums before the usual 18-way, per-voxel softmax."""
    if (parent.shape!=score.shape or parent.ndim!=2 or parent.size(1)!=17 or
            covered.shape!=(len(parent),) or covered.dtype!=torch.bool):
        raise ValueError('Need class mass, evidence and coverage for each cell')
    active = parent*covered[:,None]
    total = active.sum(0)
    lifted = (active*score.exp()).sum(0)
    ratio = torch.where(total>0.,lifted/total.clamp_min(1.e-25),1.)
    delta = torch.where(covered[:,None],score-ratio.clamp_min(1.e-25).log(),0.)
    residual = ((parent*delta.exp()).sum(0)-parent.sum(0)).abs()
    return delta,residual/parent.sum(0).clamp_min(1.e-25)


def features(cue,role):
    if cue.ndim!=2 or cue.size(-1)!=17 or role.shape!=(17,3):
        raise ValueError('Expected 17 classes and their three original roles')
    group = (cue.square()@role).sqrt()
    return torch.stack((group@role.T,cue),-1)


def score(cue,role,coefficients):
    if coefficients.shape!=(3,2):
        raise ValueError('Expected six learned values')
    return (features(cue,role)*(role@coefficients)).sum(-1)


def moments(prob,cue,y,weight,role):
    """Conditional likelihood derivatives at the current spatial prediction.

    Exclude locations without observations from the normalization. A class
    missing from the training frame contributes zero curvature and gradient.
    """
    if prob.shape!=cue.shape or weight.shape!=y.shape or weight.shape!=(len(cue),):
        raise ValueError('Unpaired sample')
    x = features(cue,role)
    w = weight[:,None]*(cue.amax(1,keepdim=True)>0.)
    law = prob*w
    law = law/law.sum(0,keepdim=True).clamp_min(1.e-25)
    truth = F.one_hot(y,18)[:,:17]*w
    mass = truth.sum(0)
    mean = (law[:,:,None]*x).sum(0)
    center = x-mean
    update = (truth[:,:,None]*center).sum(0)
    weighted = center*(law*mass)[:,:,None]
    curvature = torch.bmm(weighted.transpose(0,1).transpose(1,2),center.transpose(0,1))
    return role.T@update,(role.T@curvature.flatten(1)).view(3,2,2),role.T@mass


def solve(stats):
    """Minimum norm in any unobserved directions; same bound as original correction."""
    u,h,total = (torch.stack(parts).double().sum(0) for parts in zip(*stats))
    h = (h+h.transpose(-1,-2))*.5
    step = (torch.linalg.pinv(h,hermitian=True)@u[:,:,None]).squeeze(-1)
    adjusted = 2.*(step/2.).tanh()
    return adjusted,dict(mass=total.tolist(),gradient=u.tolist(),curvature=h.tolist(),
                         raw=step.tolist(),coefficient=adjusted.tolist())
