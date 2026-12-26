"""Sparse depth and class transport for the projected ground surface.

The camera-facing model has no scan or map at inference. Geometry only gives
a likelihood along the frustum. The student determines how much probability
belongs to drivable surface, other flat, sidewalk or terrain.
"""
import torch
import torch.nn.functional as F

from .priorocc_v7 import JointEnergyLifterV7

MODES = ('group','transport','rotated','label','simple')


def likelihood(points, voxel=.4, plane=0.):
    """Cauchy likelihood of ground-plane intersection under vertical spread.

    Spread includes the Z span of one image cell at this candidate depth and
    the vertical voxel width. The camera transform is affine in row at fixed
    optical depth, so its Z increment is identical for every row and column.
    """
    if points.ndim!=5 or points.size(-1)!=3 or points.size(2)<2 or voxel<=0:
        raise ValueError('Expected calibrated rays spanning at least two rows')
    z = points[...,2].float()-plane
    step = z[:,:,1:2,:1]-z[:,:,:1,:1]
    scale_sq = (step.square()+voxel**2)/12.
    return scale_sq/(scale_sq+z.square())


def ratio(dp, hit):
    """Density ratio with mean one; a ray far from the plane reverts to one."""
    if dp.shape!=hit.shape or dp.ndim!=4:
        raise ValueError('Expected one likelihood per candidate depth')
    weight = hit.amax(1,keepdim=True)
    mean = (hit*dp.float()).sum(1,keepdim=True)
    return 1.-weight+weight*hit/mean.clamp_min(1.e-12)


def distribute(dp,sv,r,*,depth=True):
    """Mixture of visual depth and its ground-conditioned distribution."""
    if sv.ndim!=4 or sv.size(1)!=17 or sv[:,0].shape!=dp[:,0].shape or r.shape!=dp.shape:
        raise ValueError('Expected aligned semantic and depth distributions')
    if not depth:
        return dp
    flat = sv.float().softmax(1)[:,11:15].sum(1,keepdim=True).clamp(0,1)
    return dp*(1.-flat+flat*r)


def split(z):
    """Return flat and other logits or factors on the last (class) axis."""
    return z[...,11:15],torch.cat((z[...,:11],z[...,15:]),-1)


def combine(flat,other):
    return torch.cat((other[...,:11],flat,other[...,11:]),-1)


def group_score(sv,u,v,gain,bins):
    """Exact group log-odds at u=0 plus its first-order visual residual.

    Once defined this is the model's binary logit at every candidate. The
    independent class groups are normalized exactly at the selected depths.
    """
    n,c,h,w = sv.shape
    if c!=17 or v.shape!=(n*h*w,u.size(1),17) or u.shape!=(n*bins*h*w,v.size(1)):
        raise ValueError('Inconsistent factor layout')
    a,b = split(sv.float().permute(0,2,3,1).reshape(-1,17))
    va,vb = split(v.float())
    first = (va*a.softmax(-1)[:,None]).sum(-1)-(vb*b.softmax(-1)[:,None]).sum(-1)
    change = (u.view(n,bins,h*w,-1)*first.view(n,1,h*w,-1)).sum(-1)
    anchor = a.logsumexp(-1)-b.logsumexp(-1)
    return anchor.view(n,1,h,w)+gain*change.view(n,bins,h,w)


def transport(dp,score,hit):
    """Redistribute ground mass only. Exact identities before sparse pruning.

    The total probability of each ray's ground group and the joint probability
    of each non-ground category at each depth are invariant. The new depth
    marginal and the group odds change together, with a common density ratio.
    """
    if dp.shape!=score.shape or dp.shape!=hit.shape or dp.ndim!=4:
        raise ValueError('Expected one set of aligned depth maps')
    ground = score.sigmoid()
    share = dp*ground
    mean = (share*hit).sum(1,keepdim=True)/share.sum(1,keepdim=True).clamp_min(1.e-30)
    weight = hit.amax(1,keepdim=True)
    # A ray with no usable height evidence or no ground mass stays unchanged.
    usable = mean>1.e-12
    r = torch.where(usable,1.-weight+weight*hit/mean.clamp_min(1.e-12),1.).clamp_min(1.e-20)
    return dp*((1.-ground)+ground*r),score+r.log()


def conditional_log(logits,score):
    flat,other = split(logits)
    return combine(flat.log_softmax(-1)+F.logsigmoid(score)[...,None],
                   other.log_softmax(-1)+F.logsigmoid(-score)[...,None])


class GroundLifter(JointEnergyLifterV7):
    """Two groups share the same visual factors; no full depth-class volume."""
    grouped = True

    def condition(self,points,dp,sv,u,v,mode):
        n,d,h,w = dp.shape
        score = group_score(sv,u,v,self.j_scale,d)
        if mode in ('transport','rotated','label'):
            apparent = likelihood(points,plane=-.8 if mode=='label' else 0.)
            if mode=='rotated':
                apparent = apparent.roll(h//2,2)
            dp,score = transport(dp,score,apparent)
        elif mode!='group':
            raise ValueError('Unknown ground transport policy')
        anchor = sv.permute(0,2,3,1).reshape(n*h*w,17)
        return dp,(u,score.reshape(-1)),(v,anchor)

    def live_log(self,u,v,rays,rows):
        factors,score = u
        coupling,anchor = v
        offset = torch.bmm(factors.index_select(0,rows)[:,None,:],
                           coupling.index_select(0,rays)).squeeze(1)
        logits = anchor.index_select(0,rays)+self.j_scale*offset
        return conditional_log(logits,score.index_select(0,rows))

    def compute_live_joint_q(self,s_vis_log,q_2d,alpha,u_flat,v_flat,
                             cam_id,d_id,pix_id,hw_id,n_d,hw,use_prior=True):
        if q_2d is not None:
            raise ValueError('Use the internal RGB semantic prior')
        rows = (cam_id*n_d+d_id)*hw+hw_id
        return self.live_log(u_flat,v_flat,pix_id,rows).exp()

    def pairing(self,u,v,pairs,bins,hw):
        pixel,da,db,ca,cb = pairs.unbind(1)
        origin = (pixel//hw)*(bins*hw)+pixel%hw
        left = self.live_log(u,v,pixel,origin+da*hw)
        right = self.live_log(u,v,pixel,origin+db*hw)
        delta = left-right
        return (delta.gather(1,ca[:,None])-delta.gather(1,cb[:,None])).flatten()
