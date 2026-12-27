"""A signed exchange of *observed* foreground and background appearance.

Every ray keeps the original vector-valued integral of context, not only
the depth distribution and the scalar class totals. The feature correction
has no trainable offset, so globally changing the BEV gain is impossible.
"""
import torch
from torch.nn import functional as F
from tools.eval import ownership_v221 as o

MODES = ('base','affine','symmetric','opposite','rank','wrong','near','shifted')


def contrast(context,share,radius=1):
    """Two local appearance prototypes. No camera or batch mixing."""
    if (context.ndim!=4 or share.shape!=(len(context),1,*context.shape[2:]) or radius<1):
        raise ValueError('Unmatched context and prior')
    def local(x):
        return F.avg_pool2d(x,kernel_size=radius*2+1,stride=1,padding=radius,count_include_pad=False)
    # Written as a covariance: for a constant prior the correction vanishes.
    feature = context.float()
    pi = share.float()
    q = local(pi)
    den = q*(1.-q)
    cov = local(pi*feature)-q*local(feature)
    return cov/den.clamp_min(1.e-5)


def ranked(mass,score,share):
    """Fractional capacity filling, with a common fraction for exact score ties."""
    if mass.shape!=score.shape or share.shape!=(len(mass),1):
        raise ValueError('Unmatched priority table')
    priority,idx = score.sort(descending=True,dim=1,stable=True)
    ordered = mass.gather(1,idx)
    new = F.pad(priority[:,1:]!=priority[:,:-1],(1,0),value=True)
    group = new.long().cumsum(1)-1
    grouped = torch.zeros_like(ordered).scatter_add(1,group,ordered)
    # Prefix is an exclusive cumsum. Avoid cancellation in sum-current.
    previous = F.pad(grouped[:,:-1].cumsum(1),(1,0))
    budget = share*mass.sum(1,keepdim=True)
    frac = ((budget-previous)/torch.where(grouped>0,grouped,1.)).clamp(0.,1.)
    mobile = torch.zeros_like(mass).scatter(1,idx,ordered*frac.gather(1,group))
    return mobile-mass*share


def plans(p,valid,a,z,context):
    if p.shape!=valid.shape or p.shape!=a.shape or p.shape[:1]+p.shape[2:]!=context.shape[:1]+context.shape[2:]:
        raise ValueError('Incompatible camera grids')
    plan = o.factorize(p,valid,a,z)
    u = o.flatten(a).float()
    mass,share = plan.mass,plan.share
    symmetric = o.factorize(p,valid,a,z,'symmetric').delta
    order = -torch.arange(p.size(1),device=p.device,dtype=torch.float32)[None].expand_as(u)
    delta = dict(affine=plan.delta,symmetric=symmetric,opposite=-symmetric,
                 rank=ranked(mass,u,share),wrong=ranked(mass,-u,share),near=ranked(mass,order,share))
    delta['shifted'] = delta['rank']
    field = contrast(context,o.images(share,p.shape))
    return delta,field,mass,share


def lift(sites,p,context,delta,h):
    """Add a depth-dependent signed vector with exactly zero sum per image cell."""
    if h.shape!=context.shape or delta.shape!=(sites.rays,p.size(1)):
        raise ValueError('Wrong vector or ray count')
    from tools.eval import space_v211
    return space_v211.pool(sites,p,context,(o.images(delta,p.shape),h))
