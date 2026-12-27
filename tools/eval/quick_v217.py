"""Single-pass subfloor pruning with no normalization pass or secondary spatial tower."""
import torch

from tools.eval import space_v211 as space, prior_v217 as prior


MODES = ('native','drop','other','top2','trim_ground','trim_other','other2')


def choose(valid,below,prob,mode,ground):
    """Select at most two sites in the **valid** low segment, leaving every physical site."""
    if mode not in MODES:
        raise ValueError('Unknown intervention')
    if mode=='native':
        return valid
    if mode=='drop':
        return valid & ~below
    if mode!='top2':
        if ground is None or ground.shape!=(len(prob),*prob.shape[2:]):
            raise ValueError('Missing ground predictor')
        is_ground = ground[:,None] >= .5
    if mode=='other':
        limit = ~is_ground
    else:
        # Selection is discontinuous. The subsequent pool uses the original, differentiable p.
        with torch.no_grad():
            index = torch.topk(prob.masked_fill(~(below & valid),-1.),2,dim=1,sorted=False).indices
            limit = torch.zeros_like(valid).scatter_(1,index,True)
        if mode=='trim_ground':
            limit = limit | ~is_ground
        elif mode=='trim_other':
            limit = limit | is_ground
        elif mode=='other2':
            limit = limit & ~is_ground
    return valid & (~below | limit)


def sites(xyz,prob,mode,ground=None):
    """Compute the native addresses once, including the original xy underflow convention."""
    if (xyz.ndim!=5 or xyz.shape[:-1]!=prob.shape or len(prob)%6 or not len(prob)
            or xyz.size(-1)!=3 or prob.size(1)<2):
        raise ValueError('Invalid probability lattice')
    n,d,h,w = prob.shape
    grid = (xyz-xyz.new_tensor([-40.,-40.,-1.]))/xyz.new_tensor([.4,.4,6.4])
    x,y,z = grid.long().unbind(-1)
    valid = (x>=0)&(x<200)&(y>=0)&(y<200)&(z==0)
    use = choose(valid,xyz[...,2]<-1.,prob,mode,ground)
    loc = use.flatten().nonzero().flatten()
    ray = (loc//(d*h*w))*(h*w)+loc%(h*w)
    column = y.flatten()[loc]*200+x.flatten()[loc]+(ray//(6*h*w))*40000
    return space.Sites(loc,ray,column,n//6,n*h*w)


def project(xyz,p,v,mode,ground=None):
    if mode in ('native','drop'):
        return space.pool(space.locations(xyz,floor_z=mode=='drop'),p,v)
    return space.pool(sites(xyz,p,mode,ground),p,v)


def lift(model,x,k,pose,mode='top2',weight=None):
    """Like space_v211.lift. Repeated six-view batches share the same optional predictor."""
    xyz = space.frustum(k,pose)
    p,v = space.distributions(model,x)
    ground = None
    if mode not in ('top2','native','drop'):
        if weight is None:
            raise ValueError('Expected the 257 appearance coefficients')
        ground = torch.cat([prior.predict(chunk,weight) for chunk in x.split(6)])
    return project(xyz,p,v,mode,ground)
