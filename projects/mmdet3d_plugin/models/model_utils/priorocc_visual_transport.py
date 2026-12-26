"""Lift a different RGB context vector at each depth, preserving the ray mean.

The pre-lift semantic head already maps C visual channels to K logits.
Reuse its row space to synthesize only the low-rank *changes* in semantic
logits. No dense camera x depth x context field or new parameters.
"""
import torch

MODES = ('center','reverse','direct','permuted')


@torch.no_grad()
def synthesis(weight, ridge=1.e-4):
    """Regularized minimum-norm right inverse on the logit contrast space.

    Stop gradients through the inverse. The classifier keeps the usual
    forward-path and label gradients, not an incentive to become singular.
    """
    if weight.ndim!=2 or weight.size(0)<2 or weight.size(0)>weight.size(1) or ridge<=0:
        raise ValueError('Expected a linear semantic head and positive regularization')
    k = len(weight)
    w = weight-weight.mean(0,keepdim=True)
    gram = w @ w.T
    eps = ridge*gram.diagonal().mean().clamp_min(1.e-4)
    # Lift the one-dimensional null space at the constant logit direction.
    # Solve on the small class matrix, avoiding a host/device status barrier.
    eye = torch.eye(k,device=w.device,dtype=w.dtype)
    shift = gram.diagonal().mean().clamp_min(1.e-4)
    return torch.linalg.solve_ex(gram+(shift/k)+eps*eye,w,check_errors=False).result


def factors(mode,depth,u,v,scale,weight):
    """u is flattened NDHW, v is [NHW,R,K], weight is [K,C]."""
    if mode not in MODES or depth.ndim!=4 or u.ndim!=2 or v.ndim!=3:
        raise ValueError('Invalid low-rank ray plan')
    n,d,h,w = depth.shape
    if u.size(0)!=depth.numel() or v.shape!=(n*h*w,u.size(1),weight.size(0)):
        raise ValueError('Mismatched visual and semantic factors')
    # The raw logits equal base + scale * u_d @ v. A shift common to all
    # classes must not turn into a visible context change.
    basis = synthesis(weight)
    classes = v-v.mean(-1,keepdim=True)
    if mode=='permuted':
        classes = classes.roll(5,-1)
    right = classes @ basis
    if mode=='reverse':
        right = -right
    offset = None
    if mode!='direct':
        offset = (depth[...,None]*u.reshape(n,d,h,w,-1)).sum(1).reshape(n*h*w,-1)
    return u,offset,right*scale


def query(plan,live,pixels):
    u,offset,right = plan
    r = u.index_select(0,live)
    if offset is not None:
        r = r-offset.index_select(0,pixels)
    return torch.bmm(r[:,None,:],right.index_select(0,pixels)).squeeze(1)


def make_query(mode,depth,u,v,lifter):
    with torch.autocast(device_type=depth.device.type,enabled=False):
        plan = factors(mode,depth.float(),u.float(),v.float(),lifter.j_scale.float(),
                       lifter.s_vis.weight.float().flatten(1))
    def apply(live,pixels):
        with torch.autocast(device_type=depth.device.type,enabled=False):
            return query(plan,live,pixels)
    return apply
