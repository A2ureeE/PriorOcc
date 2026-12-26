"""Shared-camera subcell priors and depth-dependent assignment.

Each stride-16 ray sees four stride-8 quadrant logits Z[q,c]. The weights
P(q|d) distribute one unit of responsibility across quadrants for each depth.
W(d,c) = sum_q (P(q|d) - 1/4) Z[q,c] is an interaction, so uniform weights or
identical subcells leave the coarse prior untouched. Three orthogonal contrasts
factor W exactly. A dense ray-by-depth-by-class tensor is never materialized.
"""
import torch
from torch import nn
import torch.nn.functional as F


def quadrants(x):
    """Return [N,4,C,H,W] ordered TL, BL, TR, BR as in quadrant_hits."""
    n,c,h,w = x.shape
    if h%2 or w%2:
        raise ValueError('Need an even spatial shape')
    return x.reshape(n,c,h//2,2,w//2,2).permute(0,5,3,1,2,4).flatten(1,2)


def contrasts(x):
    """The three non-constant orthonormal rows of a four-point Hadamard matrix."""
    a,b,c,d = x.unbind(1)
    return torch.stack(((a+b)-(c+d),(a-b)+(c-d),(a-b)-(c-d)),1)*.5


def factors(semantics,ownership):
    if semantics.shape[:2]!=ownership.shape[:2] or semantics.shape[-2:]!=ownership.shape[-2:]:
        raise ValueError('Mismatched ray layouts')
    weights = ownership.float().softmax(1)
    u = contrasts(weights).permute(0,2,3,4,1).reshape(-1,3)
    v = contrasts(semantics.float()).permute(0,3,4,1,2).reshape(-1,3,semantics.size(2))
    return u,v


def depth_component(u,probability,mode):
    """Split the added energy into depth-constant and depth-varying parts.

    Average the factors under the visual depth marginal, before live-bin
    selection. A constant class intercept can change mIoU but cannot alter
    the paired-versus-crossed log odds. These are diagnostic interventions.
    """
    if mode not in ('mean_match','centered_match'):
        raise ValueError('Choose the mean or centered contribution')
    x = u.reshape(*probability.shape,-1)
    mean = (probability.float().unsqueeze(-1)*x).sum(1,keepdim=True)
    return (mean.expand_as(x) if mode=='mean_match' else x-mean).reshape_as(u)


def shift_views(classes,batch_size):
    if batch_size<1 or classes.size(0)!=batch_size*6:
        raise ValueError('Expected six cameras per sample')
    return classes.reshape(batch_size,6,*classes.shape[1:]).roll(1,1).reshape_as(classes)


@torch.no_grad()
def landing_offset(points, probability, ownership, live, mode):
    """Shift each retained depth sample within its image cell, before voxelization.

    Evaluate on identical frozen weights. The four quadrant centres are
    ±1/4 stride along each calibrated image axis. Each retained sample
    still casts exactly one vote. No extra allocation over all D×C pairs.
    """
    if mode not in ('landing', 'reverse_landing', 'mean_landing', 'winner_landing'):
        raise ValueError('Unknown landing intervention')
    n,d,h,w = probability.shape
    if (points.shape != (n,d,h,w,3) or ownership.shape != (n,4,d,h,w)
            or min(h,w)<2 or live.ndim != 1 or live.dtype != torch.long):
        raise ValueError('Expected aligned depths, quadrant ownership and live indices')
    image, site = live // (h*w), live % (h*w)
    camera, depth = image // d, image % d
    row, col = site // w, site % w
    if mode == 'mean_landing':
        # A single spatial displacement for the entire ray, still projected
        # with the camera Jacobian of each particular depth.
        mass = (ownership.float().softmax(1)*probability.float()[:,None]).sum(2)
        weights = mass[camera,:,row,col]
    else:
        logits = ownership[camera,:,depth,row,col].float()
        if mode == 'winner_landing':
            # Ties have no preferred orientation.
            best = logits == logits.amax(1,keepdim=True)
            weights = best.float()/best.sum(1,keepdim=True)
        else:
            weights = logits.softmax(1)
    tl,bl,tr,br = weights.unbind(1)
    x = (tr+br)-(tl+bl)
    y = (bl+br)-(tl+tr)
    origin = points[:,:,0,0]
    ax = (points[:,:,0,1]-origin)[camera,depth]
    ay = (points[:,:,1,0]-origin)[camera,depth]
    sign = -.25 if mode == 'reverse_landing' else .25
    return sign*(x[:,None]*ax+y[:,None]*ay)


class SubcellPrior(nn.Module):
    """Read existing R50 features immediately before the last two downsamplings."""
    def __init__(self, classes=17, bins=88, width=32):
        super().__init__()
        self.fine = nn.Conv2d(256,width,1,bias=False)
        self.coarse = nn.Conv2d(512,width,1,bias=False)
        self.mix = nn.Sequential(nn.GroupNorm(4,width),nn.SiLU())
        self.labels = nn.Conv2d(width,classes,1)
        self.depth = nn.Conv2d(width,bins,1,bias=False)
        nn.init.zeros_(self.depth.weight)

    def forward(self,fine,coarse):
        if (fine.size(0)!=coarse.size(0) or fine.size(2)!=2*coarse.size(2)
                or fine.size(3)!=2*coarse.size(3)):
            raise ValueError('Expected matched two-scale camera features')
        x = self.fine(fine.float())
        y = self.coarse(coarse.float())
        h = self.mix(x + F.interpolate(y,size=x.shape[-2:],mode='bilinear',align_corners=False))
        return quadrants(self.labels(h)),quadrants(self.depth(h))


def supervision(semantics,ownership,hits,teacher=None):
    """Use the visible first hit or a compatible camera label, never test GT.

    Cells without geometry may use the offline histogram. With geometry, only
    add the teacher in proportion to its probability on the observed category.
    For depth, supervise which quadrant produced each visible hit. Equal-depth
    quadrants share supervision, and unsupported rays contribute nothing.
    """
    n,_,c,h,w = semantics.shape
    depth,label = [a.reshape(4,n,h,w).transpose(0,1).long() for a in hits]
    good = label>=0
    at = label.clamp_min(0).unsqueeze(2)
    target = torch.zeros_like(semantics,dtype=torch.float32).scatter_(2,at,good.unsqueeze(2).float())
    if teacher is not None:
        q = quadrants(teacher.detach()).float()
        if q.shape!=semantics.shape:
            raise ValueError('Teacher must follow the same camera and subcell order')
        # Obsolete sign/cone and train/trailer mappings cannot supply evidence.
        allowed = torch.arange(c,device=q.device)
        q = q*((allowed!=8)&(allowed!=9))[None,None,:,None,None]
        mass = q.sum(2,keepdim=True)
        # Teacher counts are nonnegative. A zero-mass cell stays zero.
        # PyTorch 1.10 can promote scalar where branches to double on CPU.
        q = q/mass.clamp_min(1.)
        trust = torch.where(good.unsqueeze(2),q.gather(2,at),torch.ones_like(mass))
        target = target + trust*q
        target = target/target.sum(2,keepdim=True).clamp_min(1.)
    ce = -(semantics.float().log_softmax(2)*target).sum()/target.sum().clamp_min(1.)
    score = ownership.float().log_softmax(1).gather(2,depth.unsqueeze(2)).squeeze(2)
    visible = good & (good.sum(1,keepdim=True)>1)
    assignment = -(score*visible).sum()/visible.sum().clamp_min(1)
    return ce,assignment
