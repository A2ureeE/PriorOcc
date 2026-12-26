"""Pre-lift semantic compatibility in calibrated camera coordinates.

No scene, frame or class-specific height labels enter projection. The fixed
features describe which layer boundaries a ray crosses. Signed increments
learn a smooth non-monotone score for each class, not a hard ground plane.
"""
import torch
from torch import nn


def boundaries(x, optical=False):
    """Four bounded ramp coordinates, not a normalized height histogram."""
    if optical:
        cuts = ((8., 2.), (16., 3.), (24., 4.), (32., 5.))
    else:
        cuts = ((-.35, .20), (.35, .25), (1.2, .45), (3., .70))
    x = x.float()
    return torch.stack([torch.sigmoid((x-c)/s) for c,s in cuts], -1)


def coordinates(points, optical=False):
    """Optical distances follow the same half-bin convention as the frustum."""
    if points.ndim != 5 or points.size(-1) != 3:
        raise ValueError('Expected camera x depth x row x column x xyz')
    n, d, h, w = points.shape[:4]
    if optical:
        if d != 88:
            raise ValueError('Optical control uses the standard 88 depth bins')
        distance = 1.25 + .5*torch.arange(d,device=points.device)
        return boundaries(distance,True)[None,:,None,None,:].expand(n,d,h,w,-1)
    return boundaries(points[...,2])


MODES = ('shared','range','height','joint')


class CalibratedPrior(nn.Module):
    """Tilt the depth marginal using the pre-lift class probabilities.

    For joint mode the same table also scores which class owns a depth.
    Each column of the table is a signed increment, initialized at zero.
    Never construct a camera x depth x class x row x column tensor.
    """
    def __init__(self, mode, classes=17):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Expected shared, range, height or joint')
        self.mode = mode
        self.table = nn.Parameter(torch.zeros(classes,4))

    def forward(self, points, depth_prob, semantic, u, v):
        n,d,h,w = depth_prob.shape
        if (points.shape!=(n,d,h,w,3) or semantic.shape!=(n,len(self.table),h,w)
                or u.shape!=(n*d*h*w,v.size(1)) or v.shape!=(n*h*w,u.size(1),len(self.table))):
            raise ValueError('Unmatched camera, depth or class factors')
        coords = coordinates(points, self.mode=='range')
        p = semantic.float().permute(0,2,3,1).softmax(-1)
        if self.mode == 'shared':
            p = torch.full_like(p, 1./p.size(-1))
        coeff = p @ self.table.float()
        tilt = (coords * coeff[:,None]).sum(-1)
        # Subtracting max before exp bounds the multiplier and does not
        # affect the normalized measure. Zero table leaves the scores intact.
        mass = depth_prob.float() * (tilt-tilt.amax(1,keepdim=True)).exp()
        dp = mass / mass.sum(1,keepdim=True).clamp_min(1.e-30)
        if self.mode == 'joint':
            # A centered partition of depth effects. Under the incoming depth
            # distribution, the expected *extra class logits* are zero.
            center = (coords*depth_prob.float()[...,None]).sum(1,keepdim=True)
            du = (coords-center).reshape(-1,4)
            dv = self.table.T[None].expand(n*h*w,-1,-1)
            u, v = torch.cat((u,du),1), torch.cat((v,dv),1)
        return dp, u, v
