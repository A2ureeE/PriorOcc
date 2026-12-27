"""Learn where a fixed number of depth intervals matters to both tasks."""
import torch
from torch import nn
from torch.nn import functional as F

from tools.eval import cost_v239 as teacher

BUDGET = teacher.BUDGET
INPUTS = ('prior','appearance','geometry','full')
TASKS = ('agree','mean','now')
CUES = 4+88+17+2*6+256


def stats(w,depth):
    total = w.sum(1,keepdim=True)
    u = w/total.clamp_min(1.e-12)
    mean = (u*depth).sum(1,keepdim=True)
    d = depth-mean
    variance = (u*d.square()).sum(1,keepdim=True)
    dev = (u*d.abs()).sum(1,keepdim=True)
    return torch.cat([total,mean,variance.sqrt(),dev,u.square().sum(1,keepdim=True),u.amax(1,keepdim=True)],1)


def describe(x,d,h,p,q,m,b):
    """State before pooling. No future image, motion label or cost input."""
    if (m.shape!=p.shape or b.shape!=p.shape or p.shape!=(len(x),88)
            or q.shape!=(len(x),17) or x.shape!=(len(x),256)
            or d.shape!=(len(x),3) or h.shape!=(len(x),1)):
        raise ValueError('Incomplete features')
    depth = torch.linspace(0.,1.,88,device=x.device,dtype=p.dtype)
    return torch.cat([d*3.,h,3.*p.sqrt(),4.*q,4.*stats(m,depth),4.*stats(b,depth),
                      F.layer_norm(x.float(),(256,))],1)


class Allocate(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in INPUTS:
            raise ValueError('Unknown allocation input')
        self.kind = kind
        mask = torch.ones(CUES)
        if kind in ('geometry','appearance'):
            mask[92:-256] = 0
        if kind in ('geometry','prior'):
            mask[-256:] = 0
        self.register_buffer('mask',mask)
        self.model = nn.Sequential(nn.Linear(CUES,64),nn.SiLU(),nn.Linear(64,BUDGET-1))
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self,desc):
        if desc.ndim!=2 or desc.shape[-1]!=CUES:
            raise ValueError('Need registered pre-lift statistics')
        return self.model(desc.float()*self.mask)

    def choose(self,desc,m,b):
        idx = self(desc).argmax(1,keepdim=True)+1
        idx = torch.where(m.sum(1,keepdim=True)>0.,idx,0)
        return torch.where(b.sum(1,keepdim=True)>0.,idx,BUDGET)


def preferences(cost,task):
    """Weight ordered pairs by agreement of current and forecast costs.

    A positive w_ij means using i instead of j lowers both local costs.
    An ambiguous pair is unconstrained in the agreement treatment.
    """
    if cost.shape!=(len(cost),BUDGET-1,2) or task not in TASKS:
        raise ValueError('Seven choices and two independent costs required')
    diff = cost[:,None,:,:]-cost[:,:,None,:]
    if task=='agree':
        weight = diff.amin(-1)
    elif task=='mean':
        weight = diff.mean(-1)
    else:
        weight = diff[...,0]
    return weight.clamp_min(0.)


def objective(logits,cost,task):
    if logits.shape!=cost.shape[:2]:
        raise ValueError('Mismatched action set')
    w = preferences(cost,task)
    logits_diff = logits[:,None,:]-logits[:,:,None]
    return (F.softplus(logits_diff)*w).sum(),w.sum()
