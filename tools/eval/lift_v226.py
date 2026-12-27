"""Inject a semantic/role coupling into the existing visual lift.

The distribution over depth stays unchanged. A class applies one bounded
affine modulation of the 64 visual channels. Because this is linear in the
class masses, the two-factor plan avoids D × C as well as D × C × channels.
The same two roles can be exported to a history readout without the labels.
"""
import torch
from torch import nn

from tools.eval import prior_v221 as f, ownership_v221 as o, quick_v217 as quick

space = quick.space
MODES = ('none','constant',*o.MODES)
SUPPORT = ('native','drop','top2','trim_ground','other','floor')


def physical(xyz):
    return ((xyz>=xyz.new_tensor([-40.,-40.,-1.])) & (xyz<xyz.new_tensor([40.,40.,5.4]))).all(-1)


def addresses(xyz,p,support,features,weight=None):
    if support not in SUPPORT:
        raise ValueError('Unknown pooling support')
    if support=='floor':
        return space.locations(xyz,floor_xy=True,floor_z=True)
    if support in ('native','drop'):
        return space.locations(xyz,floor_z=support=='drop')
    ground = None
    if support in ('other','trim_ground'):
        if weight is None or weight.shape!=(257,):
            raise ValueError('Missing ground predictor')
        ground = torch.cat([quick.prior.predict(chunk,weight) for chunk in features.split(6)])
    return quick.sites(xyz,p,support,ground)


class Modulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.Parameter(torch.zeros(17,128))

    def transform(self,q,x):
        scale,bias = (q.float()@self.params.float().tanh()).chunk(2,dim=1)
        return .35*scale*x+1.05*bias

    def forward(self,sites,p,x,plan,*,constant=False):
        """Keep every legacy contribution including the chosen subfloor context."""
        if len(plan.mass)!=sites.rays or plan.mass.size(1)!=p.size(1):
            raise ValueError('Prior does not correspond to visual context')
        z = o.flatten(x)
        q = plan.classes if not constant else torch.full_like(plan.classes,1./17)
        a = self.transform(q,z)
        b = self.transform(plan.contrast,z)
        # The constant control uses the independent plan, so its delta is zero.
        return space.pool(sites,p,x,(o.images(plan.mass,p.shape),o.images(a,x.shape)),
                          (o.images(plan.delta,p.shape),o.images(b,x.shape)))


class Front(nn.Module):
    def __init__(self,model,prior,support='top2',mode='paired',weight=None):
        super().__init__()
        if mode not in MODES or support not in SUPPORT:
            raise ValueError('Unknown intervention')
        self.model = model
        self.prior = prior
        self.support,self.mode = support,mode
        self.register_buffer('ground',weight)
        self.adapter = Modulator()

    def lift(self,x,k,pose,roles=False,mode=None):
        mode = self.mode if mode is None else mode
        if mode not in MODES or (mode=='none' and roles):
            raise ValueError('Invalid interaction with semantic roles')
        xyz = space.frustum(k,pose)
        p,visual = space.distributions(self.model,x)
        loc = addresses(xyz,p,self.support,x,self.ground)
        if mode=='none':
            return space.pool(loc,p,visual)
        z,a = self.prior(x,xyz)
        plan = o.factorize(p,physical(xyz),a,z,'independent' if mode=='constant' else mode)
        bev = self.adapter(loc,p,visual,plan,constant=mode=='constant')
        if roles:
            if mode=='constant':
                raise ValueError('A blind control has no semantic interpretation')
            return bev,o.reduce_roles(plan,loc)
        return bev

    def forward(self,x,k,pose,*,mode=None):
        return self.model.spatial(self.lift(x,k,pose,mode=mode))


def class_weights(targets,ids):
    """Frozen train-only support. Empty is part of the loss, outside mIoU17."""
    labels,masks = targets
    counts = torch.zeros(18,dtype=torch.long)
    for i in ids:
        gt = labels[i]
        counts += torch.bincount(gt[masks[i] & (gt<18)].long(),minlength=18)
    if counts.sum()==0:
        raise ValueError('Missing current supervision')
    weights = (counts.sum().float()/counts.clamp_min(1)).pow(1./3.).clamp(max=20.)
    return counts,weights


def objective(pred,y,visible,weights):
    if pred.shape!=(*y.shape,18) or visible.shape!=y.shape or visible.dtype!=torch.bool:
        raise ValueError('Unmatched spatial output')
    keep = visible & (y<18)
    return torch.nn.functional.cross_entropy(pred[keep].float(),y[keep].long(),weight=weights)
