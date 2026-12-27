"""Score class and distance together at every possible depth cut.

For each visible image cell the four annotated quadrant hits define a
finite empirical measure on (depth, class). Splitting a ray at a depth
turns that into an ordinary 2 x 17 categorical outcome. Score both sides:
omitting one side would confound class calibration with an ordering bias.
"""
import torch


MODES = ('cuts_joint','cuts_independent','cuts_marginal')


def distribution(depth,classes,bins,c,dtype):
    """[N,Q] hit tables -> [N,D,C]; negative class denotes an unseen quadrant."""
    if depth.ndim!=2 or depth.shape!=classes.shape or c<2 or bins<2:
        raise ValueError('Expected two aligned hit tables')
    good = classes>=0
    weight = good.to(dtype)/good.sum(1,keepdim=True).clamp_min(1).to(dtype)
    ix = torch.where(good,depth*c+classes,0)
    mass = weight.new_zeros(len(weight),bins*c).scatter_add_(1,ix,weight)
    return mass.reshape(-1,bins,c)


def at_cuts(joint):
    """Probabilities before/after every interior boundary, without an extra end bin."""
    left = joint.cumsum(1)
    return left[:,:-1], left[:,-1:]-left[:,:-1]


def components(joint,labels,mode):
    if mode not in MODES or joint.shape!=labels.shape or joint.ndim!=3 or joint.size(1)<2:
        raise ValueError('Invalid distributional comparison')
    depth = joint.sum(2)
    truth = labels.sum(2)
    gap = (depth-truth).cumsum(1)[:,:-1]
    geometry = 2.*gap.square().mean(1)
    if mode=='cuts_marginal':
        semantic = (joint.sum(1)-labels.sum(1)).square().sum(1)
    else:
        if mode=='cuts_independent':
            labels = truth[:,:,None]*labels.sum(1,keepdim=True)
        near,far = at_cuts(joint-labels)
        semantic = (near.square()+far.square()).sum(2).mean(1)
    return geometry,semantic


def projected(dp,pack,pixels):
    """Query all 88 offsets only for cells in this supervised chunk."""
    vis,_,u,v,lifter = pack
    n,d,h,w = dp.shape
    if (vis.shape!=(n,17,h,w) or u.shape[0]!=n*d*h*w or v.shape[0]!=n*h*w
            or v.shape[1:]!=(u.size(1),17) or not pixels.ndim==1):
        raise ValueError('Expected a low-rank camera student')
    hw = h*w
    cam = pixels//hw
    yy,xx = pixels%hw//w,pixels%w
    depth = dp[cam,:,yy,xx]
    basis = u.reshape(n,d,hw,-1)[cam,:,pixels%hw]
    logits = vis[cam,:,yy,xx][:,None]+lifter.j_scale*torch.bmm(basis,v[pixels])
    return depth[:,:,None]*logits.softmax(2)


def objective(dp,pack,hits,mode,chunk=1024):
    """An equal-weight score per supported image cell, not per retained point."""
    d,c = hits
    if (d.shape!=c.shape or d.shape!=(4,dp.size(0)*dp.size(2)*dp.size(3))
            or mode not in MODES or chunk<1):
        raise ValueError('Expected four aligned quadrants and a known score')
    selected = (c>=0).any(0).nonzero().flatten()
    empty = dp.reshape(-1)[0]*0.
    if not len(selected):
        return empty,empty
    ranges,classes = [],[]
    from torch.utils.checkpoint import checkpoint
    def query(pixels):
        law = projected(dp,pack,pixels)
        target = distribution(d[:,pixels].T,c[:,pixels].T,dp.size(1),17,law.dtype)
        a,b = components(law,target,mode)
        return torch.stack((a.sum(),b.sum()))
    for ids in selected.split(chunk):
        if dp.is_cuda and torch.is_grad_enabled():
            value = checkpoint(query,ids,use_reentrant=False,preserve_rng_state=False)
        else:
            value = query(ids)
        ranges.append(value[0])
        classes.append(value[1])
    return torch.stack(ranges).sum()/len(selected),torch.stack(classes).sum()/len(selected)
