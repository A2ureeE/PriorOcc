"""A two-scale depth measure and controls for image-location confounds.

There are exactly eight equal-mass intervals across both scales. Their
mixture has the same total mass and centre of mass as the dense input.
"""
import torch
from tools.eval import quadrature_v232 as rule

MODES = ('control','roll','camera','permuted','pixel','row','fixed','probability','uncertainty')


def profile(p,valid,score,z):
    plan = rule.o.assign(p,valid,score,z)
    m = plan.mobile.clamp_min(0.).minimum(plan.mass)
    n = rule.count_by_spread(m,plan.mass-m,8)
    n = torch.where((n>0)&(n<8),8-n,n)
    share = torch.where(n<=4,plan.share,1.-plan.share)
    # If the vision prior is degenerate, keep all slots on the one
    # observed group. A ray can have zero legal depth in the frustum.
    use = (n>0)&(n<8)
    return torch.minimum(n,8-n),torch.where(use,share,0.)


def transform(n,alpha,mode):
    if n.shape!=(4224,1) or alpha.shape!=n.shape:
        raise ValueError('Six aligned views required')
    if mode=='control':
        return n,alpha
    a,b = n.reshape(6,16,44),alpha.reshape(6,16,44)
    if mode=='roll':
        a,b = a.roll(22,2),b.roll(22,2)
    elif mode=='camera':
        a,b = a.roll(3,0),b.roll(3,0)
    elif mode=='permuted':
        # Deterministic 1:1 reindexing of all rays, preserving the
        # empirical joint distribution of the two schedule parameters.
        idx = (torch.arange(4224,device=n.device)*137+83)%4224
        a,b = n[idx],alpha[idx]
    else:
        raise ValueError('Not a permutation')
    return a.reshape(-1,1),b.reshape(-1,1)


def from_moments(moments,mode):
    # Mean schedule over training frames, grouped by ignored dimensions.
    n,a = moments.reshape(2,6,16,44).unbind(0)
    if mode=='pixel':
        pass
    elif mode=='row':
        n,a = (q.mean(2,keepdim=True).expand_as(q) for q in (n,a))
    elif mode=='fixed':
        n,a = (q.mean().expand_as(q) for q in (n,a))
    else:
        raise ValueError('Unknown training aggregate')
    return n.reshape(-1,1).round().long().clamp(1,4),a.reshape(-1,1).clamp(0.,1.)


def mix(w,n,alpha):
    if n.shape!=(len(w),1) or alpha.shape!=n.shape:
        raise ValueError('Expected one mixing weight per row')
    x = rule.integrate(w,n,8)
    y = rule.integrate(w,8-n,8)
    return x*alpha+y*(1.-alpha)


def predicted(p,active,a,z,mode):
    if mode=='probability':
        # Posterior over movable vs. the rest. No learned conditional order.
        group = torch.arange(17,device=p.device)
        keep = ((group>=2)&(group<=7))|(group==9)|(group==10)
        u = (z.softmax(1)*keep).sum(1,keepdim=True).clamp(0.,1.)
    elif mode=='uncertainty':
        # Concentration of a depth distribution, independent of class.
        w = p*active
        u = (w/w.sum(1,keepdim=True).clamp_min(1.e-16)).square().sum(1,keepdim=True).clamp(0.,1.)
    else:
        return transform(*profile(p,active,a,z),mode)
    alpha = torch.maximum(u,1.-u)
    left,right = (1.-alpha).pow(1./3.),alpha.pow(1./3.)
    n = (8.*left/(left+right)).round().long().clamp(1,4)
    return n,alpha
