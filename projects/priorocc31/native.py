"""One native visual lift and conditional 2D evidence on the same rays."""
import math

import torch
from torch.nn import functional as F

from tools.eval import fast_v308 as kernels

old = kernels.ev.old


def marginal_code(p,xyz,code):
    """Independent coupling on the in-grid depths, preserving both marginals.

    This is a counterfactual used for ablation only. Invalid depths do not
    contribute to either method, including those retained by the visual lift.
    """
    if p.ndim!=2 or p.size(1)!=88 or xyz.shape!=(*p.shape,3) or code.shape!=(len(p),102):
        raise ValueError('Expected 88 bins and six coefficients per category')
    index = ((xyz-xyz.new_tensor([-40.,-40.,-1.]))*2.5).floor()
    inside = ((index>=0.) & (index<index.new_tensor([200.,200.,16.]))).all(-1)
    rank = (2.*p.cumsum(1)-p-1.).clamp(-1.,1.)
    h = ((xyz[:,:,2]-2.2)/3.2).clamp(-1.,1.)
    phi = torch.stack((torch.ones_like(rank),rank,1.-rank.square(),
                       torch.log1p(88.*p)/math.log(89.),h,h.square()),2)
    q = torch.bmm(phi,code.reshape(-1,6,17)).softmax(2)
    mass = p*inside
    total = mass.sum(1,keepdim=True)
    classes = (q*mass[:,:,None]).sum(1)
    # An empty ray will never be written. Use finite logits even in this case.
    logit = (classes/total.clamp_min(1.e-30)).clamp_min(1.e-30).log()
    out = F.pad(logit,(0,85))
    baseline = mass[:,:,None]*logit.softmax(1)[:,None,:]
    errors = torch.stack(((baseline.sum(1)-classes).abs().amax(),
                          (baseline.sum(2)-mass).abs().amax(),
                          ((q*mass[:,:,None]-baseline).abs().sum()*.5),
                          mass.sum()))
    return out,errors


def image_code(student,layer,xyz,shifted=False):
    direction = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
    image = F.layer_norm(kernels.o.flatten(layer),(256,))
    if shifted:
        image = image.view(6,16,44,256).roll(22,2).view(-1,256)
    return student.net(torch.cat([image,4.*direction],1)).contiguous()


def lift(body,feature,k,e):
    """Use M1's native visual admission, aggregation and rounding unchanged."""
    xyz = old.space.frustum(k,e)
    depth,visual = old.space.distributions(body,feature)
    sites,ratio,_ = old.compact(xyz,depth,None,None,'native')
    grid = old.scatter(visual,sites,ratio)
    return grid,xyz,kernels.o.flatten(depth).contiguous()


def write(xyz,p,code,weight,keep=False):
    """Write semantics without reallocating appearance or changing the visual tensor."""
    kernels.ev.check(xyz,p)
    if (code.shape!=(4224,102) or weight.shape!=(2,4) or
            any(v.device!=p.device or v.dtype!=p.dtype or not v.is_contiguous() for v in (code,weight))):
        raise ValueError('Expected aligned 17-class evidence')
    cell = p.new_zeros((80000,17))
    support = p.new_empty(p.shape,dtype=torch.uint8)
    kernels._categorize[(4224,)](p,xyz,code,support,cell,num_warps=4,enable_fp_fusion=False)
    shift = torch.empty_like(cell)
    kernels.ev._adjust[(1250,)](cell,weight,shift,64,num_warps=4)
    cue = None
    if keep:
        cue = p.new_empty((80000,20),dtype=torch.float16)
        kernels._unpack[(1250,)](cell,cue,64,num_warps=4)
    return shift,cue
