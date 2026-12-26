"""Sparse supervision of the actual first-surface (depth, class) distribution.

For a ray with m labeled sub-rays the target puts 1/m at each observed pair.
The product control keeps both marginals exactly while removing assignment.
The support objective reduces pressure on depths above the deployment threshold.
Only training labels enter this file. No new network parameters or inputs.
"""
import torch


MODES = ('product', 'paired', 'support')


@torch.no_grad()
def targets(hits, shape, classes):
    depth, label = hits
    n, d, h, w = shape
    if depth.shape != (4,n*h*w) or depth.shape != label.shape:
        raise ValueError('Expected four quadrants in scene-major view order')
    ok = (label >= 0) & (label < classes) & (depth >= 0) & (depth < d)
    quad, pix = ok.nonzero(as_tuple=True)
    count = ok.sum(0).clamp_min(1)
    frac = 1./count[pix].float()
    cls, z = label[quad,pix].long(), depth[quad,pix].long()
    # Repeated labels and repeated depths add their observed mass.
    marginal = frac.new_zeros(n*h*w*classes)
    marginal.index_add_(0, pix*classes+cls, frac)
    return pix, z, cls, frac, marginal.view(-1,classes)


def loss(dp, pack, hits, weights, mode):
    """Replace the central-ray support term, leaving the rest of v9.6 intact.

    Class weights are applied to each joint atom *before* forming the control
    marginals, so both labels and depth supervision have identical total mass
    even on mixed rays. No unlabelled quadrant contributes a free-space vote.
    """
    if mode not in MODES:
        raise ValueError('Unknown surface target')
    anchor, alpha, u, v, lifter = pack
    n, d, h, w = dp.shape
    c = anchor.size(1)
    if anchor.shape != (n,c,h,w) or weights.shape != (c+1,):
        raise ValueError('Expected aligned semantic prior and class weights')
    pix, z, cls, frac, marginal = targets(hits, dp.shape, c)
    hw = h*w
    cam, local = pix//hw, pix%hw
    q = lifter.compute_live_joint_q(anchor, None, alpha, u, v, cam, z, pix, local, d, hw)
    p = dp.reshape(-1)[(cam*d+z)*hw+local].float()
    mass = frac * weights[cls]
    if mode == 'product':
        counts = marginal * weights[:c]
        mean = counts / counts.sum(1,keepdim=True).clamp_min(1.e-8)
        category = -(mean[pix]*q.float().clamp_min(1.e-8).log()).sum(1)
    else:
        category = -q.float().gather(1,cls[:,None]).flatten().clamp_min(1.e-8).log()
    depth = -p.clamp_min(1.e-8).log()
    if mode == 'support':
        # log(1 + threshold/p) is a smooth penalty for missing a retained bin.
        # Its derivative wrt -log p is 1/(1 + d*p), small for confident hits.
        depth = torch.log1p(1./(d*p.clamp_min(1.e-8)))
    return ((depth+category)*mass).sum()/mass.sum().clamp_min(1.e-8)
