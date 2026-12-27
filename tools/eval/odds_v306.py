"""A permutation-equivariant observation update with separate presence and class odds."""
import torch
from torch import nn

from tools.eval import terminal_v299 as tip

ARMS = ('group','aligned','uniform','wrong','teacher','roll','iou','iou_wrong')
STUDENT = {'wrong':'displaced','iou_wrong':'displaced','teacher':'clear','roll':'roll',
           'reverse':'height_reverse','shift':'height_image'}


def equal_mass(q):
    return (q.square().sum(-1,keepdim=True)/17.).sqrt().expand_as(q)


def correct(u,q,weight,uniform=False):
    """Normalized probabilities in, normalized probabilities out. No class index input."""
    if u.shape!=(*q.shape[:-1],18) or q.shape[-1]!=17 or weight.shape!=(6,4):
        raise ValueError('Use one 17-class prior per 18-class spatial observation')
    x = u.float()
    q = q.float()
    if uniform:
        q = equal_mass(q)
    g = q.square().sum(-1,keepdim=True).sqrt()
    im = q/g.clamp_min(1.e-15)
    fg = x[...,:17]
    present = fg.sum(-1,keepdim=True)
    cond = fg/present.clamp_min(1.e-15)
    bev = cond.sqrt()
    concentration = cond.square().sum(-1,keepdim=True)
    certainty = im.square().square().sum(-1,keepdim=True)
    agreement = (bev*im).sum(-1,keepdim=True)
    features = torch.cat([torch.ones_like(g),g,present,concentration,certainty,agreement],-1)
    a,b,c,d = (g*4.*torch.tanh((features@weight)*.25)).split(1,-1)
    score = cond*(b*bev+c*im+d*bev*im).exp()
    labels = score/score.sum(-1,keepdim=True).clamp_min(1.e-15)
    odds = present*a.exp()
    free = x[...,17:]
    output = torch.cat([odds*labels,free],-1)/(odds+free).clamp_min(1.e-15)
    return torch.where(g>0.,output,x)


class Update(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        if arm not in ARMS:
            raise ValueError('Unregistered observation')
        if arm=='group':
            self.old = tip.x.tr.Evidence('only_prior')
        else:
            self.weight = nn.Parameter(torch.zeros(6,4))

    def forward(self,u,cue):
        if self.arm=='group':
            return self.old(u,torch.nn.functional.pad(cue[...,:17],(0,3)))
        return correct(u,cue[...,:17],self.weight,self.arm=='uniform')

    def volume(self,raw,cue,factor=2):
        if raw.shape!=(200,200,16,18) or factor!=2 or cue.shape!=(80000,20):
            raise ValueError('Expected the pooled front prior and full spatial output')
        ids = tip.x.tr.compact(torch.arange(640000,device=raw.device),factor)
        prob = raw.float().softmax(-1).reshape(-1,18)
        return self(prob,cue[ids,:17]).view_as(raw).half().contiguous()


def belief(semantic,joint):
    """Smooth probabilities with exactly the two decision boundaries in the time head."""
    top = joint[:,:17].amax(1,keepdim=True)
    p = top/(top+joint[:,17:]).clamp_min(1.e-15)
    return p*tip.law.normalize(semantic)


def summarize(prob,y):
    """True support, soft intersection and union for each non-empty class."""
    if prob.shape!=(len(y),17):
        raise ValueError('Need non-empty probabilities')
    target = (y[:,None]==torch.arange(17,device=y.device)[None]).to(prob.dtype)
    tp = (target*prob).sum(0)
    return torch.stack([target.sum(0),tp,target.sum(0)+(prob*(1.-target)).sum(0)])


def influence(prob,y,stat):
    """Gradient of a macro Jaccard loss using detached full-epoch totals."""
    if stat.shape!=(3,17) or stat.requires_grad:
        raise ValueError('Expected fixed reference totals')
    valid = (stat[0]>0).float()
    denom = stat[2].clamp_min(1.e-15)
    jaccard = stat[1]/denom
    _,positive,union = summarize(prob,y).unbind()
    return (valid*(jaccard*union-positive)/denom).sum()/valid.sum().clamp_min(1.)
