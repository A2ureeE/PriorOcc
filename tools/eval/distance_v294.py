"""Class budgets from the image, class-specific depth distributions from the ray.

Exclude unknown sites in the training objective only. Inference sees the
physical projection support and the frozen depth distribution.
"""
import torch
from tools.eval import category_v290 as category

MODES = ('full','shared','displaced','noempty','clear','roll')
CASES = ('normal','flat','average','change','shift','uniform','ignore')


class Student(category.Prior):
    def __init__(self,treatment='full'):
        super().__init__('height')
        if treatment not in MODES:
            raise ValueError('Unknown depth supervision')
        self.treatment = treatment
        # Start exactly at the current depth distribution for each class.
        with torch.no_grad():
            self.net[-1].weight[17:].zero_()
            self.net[-1].bias[17:].zero_()

    def field(self,image,direction,origin,p):
        z,a,phi = super().field(image,direction,origin,p)
        if self.treatment=='shared':
            a = a.mean(2,keepdim=True).expand_as(a)
        return z,a,phi


def conditional_loss(a,phi,p,y,balance,use_free=True):
    """Compute one masked depth normalization for each present class on a ray.

    The target is the original p restricted to the true class. Per-class
    weights within an example come from the original sqrt(p) supervision.
    A ray without non-empty labels has no conditional location target.
    """
    if (p.shape!=y.shape or phi.shape[:2]!=p.shape or balance.shape!=(17,)
            or a.shape!=(len(p),phi.size(-1),17)):
        raise ValueError('Unregistered labels')
    visible = (y<(18 if use_free else 17))&(p>0)
    i,d = torch.where((y<17)&visible)
    label = y[i,d].long()
    pairs,ix = torch.unique(i*17+label,return_inverse=True)
    r,c = pairs//17,pairs%17
    selected = a.transpose(1,2)[r,c]
    gain = torch.bmm(phi[r],selected[:,:,None]).squeeze(2)
    support = visible[r]
    at = torch.where(support,p[r],1.).double().log().to(gain.dtype)+gain
    log_depth = at.masked_fill(~support,-torch.inf).log_softmax(1)
    weight = p[i,d]
    # CUDA FP32 atomic sums may flush a singleton subnormal to zero even
    # though the original softmax still has a positive bin. Preserve the
    # target ratios in FP64 before casting the normalized probabilities.
    norm = weight.new_zeros(len(r),dtype=torch.float64).index_add_(0,ix,weight.double())
    truth = (weight.double()/norm[ix]).to(weight.dtype)
    # KL instead of cross entropy makes the minimum independent of the spread
    # of true surfaces on each ray. No log of a nonexistent pair is taken.
    point = truth*(truth.clamp_min(1.e-35).log()-log_depth[ix,d])
    kl = weight.new_zeros(len(r)).index_add_(0,ix,point)
    amount = weight.new_zeros(len(r)).index_add_(0,ix,weight.sqrt())
    count = weight.new_zeros(len(p)).index_add_(0,r,amount)
    cost = balance[c]*amount/count[r].clamp_min(1.e-30)
    return (cost*kl).sum()/cost.sum().clamp_min(1.e-30)


def objective(net,example,balance):
    image,direction,origin,p,y,labels = example
    z,a,phi = net.field(image,direction,origin,p)
    marginal = -(labels*z.log_softmax(1)).sum()/labels.sum().clamp_min(1.e-12)
    term = conditional_loss(a,phi,p,y,balance,net.treatment!='noempty')
    return marginal,term


def budget(z,a,mode):
    if mode not in CASES:
        raise ValueError('Unknown intervention')
    s = z.softmax(1)
    if mode=='flat':
        a = torch.zeros_like(a)
    elif mode=='average':
        a = a.mean(2,keepdim=True).expand_as(a)
    elif mode=='shift':
        s = category.shift(s)
    elif mode=='uniform':
        s = torch.full_like(s,1./17.)
    elif mode=='change':
        a = torch.roll(a,1,dims=-1)
    elif mode=='ignore':
        # Pool according to this image's expected class score, but suppress
        # class-specific differences in the subsequent conditional softmax.
        a = (a*s[:,None,:]).sum(2,keepdim=True).expand_as(a)
    return s,a


def allocate(p,valid,s,a,phi,check=False):
    """Sparse conditional law. Preserve zero-probability sites and empty rays."""
    if (valid.dtype!=torch.bool or valid.shape!=p.shape or s.shape!=(len(p),17)
            or phi.shape[:2]!=p.shape or a.shape!=(len(p),phi.size(-1),17)):
        raise ValueError('Unregistered class evidence')
    rows,bins = torch.where(valid)
    w = p[rows,bins]
    g = torch.bmm(phi[rows,bins,None,:],a[rows]).squeeze(1)
    ids = rows[:,None].expand(-1,17)
    positive = w[:,None]>0
    logit = (torch.where(positive,w[:,None],1.).log()+g).masked_fill(~positive,-torch.inf)
    peak = s.new_full(s.shape,-torch.inf).scatter_reduce_(0,ids,logit.detach(),'amax',include_self=True)
    shifted = logit-torch.where(peak.isfinite(),peak,0.)[rows]
    raw = torch.exp(shifted)
    denom = torch.zeros_like(s).index_add_(0,rows,raw)
    total = (p*valid).sum(1,keepdim=True)
    desired = s*total
    scale = desired/torch.where(denom>0,denom,1.)
    mass = scale.index_select(0,rows)*raw
    if check:
        torch.testing.assert_close(torch.zeros_like(s).index_add_(0,rows,mass),desired,rtol=5.e-5,atol=2.e-6)
        if not torch.isfinite(mass).all() or (mass<0.).any() or mass[w==0].count_nonzero():
            raise ValueError('Invalid class assignment')
    return rows,bins,mass


def law(net,image,direction,origin,p,valid,mode='normal',check=False):
    if net.treatment=='displaced':
        image = category.shift(image)
    z,a,phi = net.field(image,direction,origin,p)
    s,a = budget(z,a,mode)
    return allocate(p,valid,s,a,phi,check)


def marginal(p,rows,bins,mass):
    result = p.clone()
    result[rows,bins] = mass.sum(1)
    return result
