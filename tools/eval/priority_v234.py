"""Predict ray priorities from the same image features as the foreground prior.

There is one camera stream. A single final set of depth weights goes into
the spatial network. No task cost, target, or future observation is needed
by the predictor. Training code lives in train_v234.py.
"""
import torch
from torch import nn
from torch.nn import functional as F

from tools.eval import dual_v233 as d, ownership_v221 as o

KINDS = ('semantic','flat','visual','position')


class Priority(nn.Module):
    """Condition the depth preferences on one pre-lift class distribution.

    Six scalar coefficients per image cell refer to the same six functions
    at every depth. This avoids expanding the FPN descriptor over the ray.
    All controls use the same learned dimensions and initialization.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256+3+17,96),nn.SiLU(),nn.Linear(96,88+6))
        self.register_buffer('depth',torch.arange(1.,45.,.5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,direction,altitude,prob,classes,source,kind='semantic'):
        if (features.shape!=(len(prob),256) or direction.shape!=(len(prob),3)
                or altitude.shape!=(len(prob),1) or prob.shape!=(len(prob),88)
                or source.shape!=prob.shape or classes.shape!=(len(prob),17)
                or kind not in KINDS):
            raise ValueError('One image descriptor per calibrated ray required')
        visual = F.layer_norm(features.float(),(256,))
        if kind=='position':
            visual = torch.zeros_like(visual)
        q = classes.float() if kind in ('semantic','flat') else torch.zeros_like(classes,dtype=torch.float32)
        role = 2.*source-1. if kind=='semantic' else torch.zeros_like(prob)
        hidden = self.net(torch.cat([visual,4.*direction.float(),4.*q],1)).float()
        raw,terms = hidden.split([88,6],1)
        a,b,c,e,f,g = terms.split(1,1)
        # Level, proximity to the ground, depth likelihood, location in the
        # ray CDF, foreground score and local peak strength. The weights
        # multiplying these cues are per ray rather than per voxel.
        h = altitude+direction[:,2:]*self.depth
        cdf = 2.*prob.cumsum(1)-prob-1.
        envelope = F.avg_pool1d(prob[:,None],5,1,2)[:,0]
        ridge = (prob-envelope)/(prob+envelope).clamp_min(1.e-12)
        logits = (raw+a*h.clamp(-1.,2.)+b*torch.exp(-h.abs()*2.)+c*prob.sqrt()*3.
                  +e*cdf+f*role+g*ridge)
        return logits.sigmoid()


def assign(prob,active,source,logits,kind='semantic'):
    if kind=='semantic':
        plan = o.assign(prob,active,source,logits)
        return d.split(plan.mass,plan.mobile)
    if kind not in KINDS:
        raise ValueError('Unknown conditioning')
    # An independent coupling yields exactly the untyped metric. A row
    # class prior may still inform the scores in the flat control.
    mass = prob*active
    return d.split(mass,torch.zeros_like(mass))


def changes(model,prior,x,xyz,p,active,kind='semantic',inverse=False):
    if p.ndim!=4 or len(p)%6 or xyz.shape!=(*p.shape,3) or active.shape!=p.shape:
        raise ValueError('Unmatched deployment frustum')
    ray = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
    height = xyz[:,0,:,:,2].reshape(-1,1)-ray[:,2:]
    features,prob = o.flatten(x),o.flatten(p)
    if kind in ('semantic','flat'):
        z,logit = prior.rows(features,ray)
        source = logit.sigmoid()
    else:
        source,z = torch.zeros_like(prob),prob.new_zeros(len(prob),17)
    roles = assign(prob,o.flatten(active),source,z,kind)
    u = model(features,ray,height,prob,z.softmax(1),source,kind)
    swap = d.metric(roles,1.-u if inverse else u)
    return o.images(swap,p.shape)


def precision_cost(roles,pred,target,field):
    """Variance of pairwise errors weighted by the true local cost span.

    span * A * target == -A * field for a nondegenerate ray. This makes
    the term linear in the student equivalent to a task directional loss.
    Constant offsets (including a uniform priority) have no effect.
    Returns numerator and normalization separately for unbiased pooling.
    """
    if pred.shape!=target.shape or target.shape!=field.shape:
        raise ValueError('Need matching priority and cost tables')
    with torch.no_grad():
        mask = roles.total>0.
        upper = field.masked_fill(~mask,-torch.inf).amax(1,keepdim=True)
        lower = field.masked_fill(~mask,torch.inf).amin(1,keepdim=True)
        span = torch.where(mask.any(1,keepdim=True),upper-lower,0.)
        energy = (span*d.inner(roles,target,target)).sum()
    x = pred-target
    loss = (span*d.inner(roles,x,x)).sum()
    return loss,energy
