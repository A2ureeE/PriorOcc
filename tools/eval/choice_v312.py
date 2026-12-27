"""A single shared score for causal trajectory and class hypotheses.

Raw votes at an anchor are ordered by (world, local) x (now, past).
The front semantic field is read at each hypothesis' current camera-
registered location. No target or later exposure is a model input.
"""
import torch
from torch import nn
from torch.nn import functional as F
from tools.eval import trace_v245 as tr

LEGACY = ('refit','raw')
ARMS = (*LEGACY,'plain','blind','coverage','semantic','wrong','teacher','roll')
SOURCES = {'coverage':'height','semantic':'height','wrong':'displaced','teacher':'clear','roll':'roll'}


def normalize(p):
    return p/p.sum(-1,keepdim=True).clamp_min(1.e-12)


def rows(current,previous,maps,first,second,ids,cold=False):
    """Read true measured motion with the exact time and height conventions."""
    n = ids.size(1)
    if ids.shape!=(5,n) or ids.dtype!=torch.long or maps.shape!=(5,3,40000):
        raise ValueError('Expect a matching origin per query')
    times = torch.arange(5,device=ids.device)[:,None]
    i,j = [maps[:,k].gather(1,ids//16).long() for k in (0,1)]
    z = ids%16
    def moving(p,col,shift,delta):
        base = p.view(-1,16,18)[col.clamp_min(0),z]*(col>=0)[...,None]
        if shift is None or not len(shift.field):
            return base
        at = times-delta
        loc = shift.lookup[at.clamp_min(0),col.clamp_min(0)].long()
        use = (col>=0)&(at>=0)&(loc>=0)
        return torch.where(use[...,None],shift.field[loc.clamp_min(0),z],base)
    a = moving(current,i,first,1)
    b = moving(previous,j,second,0)
    u,v = (p.view(-1,18)[ids] for p in (current,previous))
    if cold:
        b = torch.zeros_like(b)
        v = torch.zeros_like(v)
    return torch.stack([a,b,u,v],2)


def hints(cue,maps,ids):
    col = maps[:,0].gather(1,ids//16).long()
    world = col.clamp_min(0)*16+ids%16
    a = cue[tr.compact(world,2),:17]*(col>=0)[...,None]
    u = cue[tr.compact(ids,2),:17]
    return torch.stack((a,u),2)


def objective(p,y):
    """Vectorized mean of the five original log-overlap and likelihood losses."""
    if p.shape!=(5,y.shape[1],18) or y.shape!=p.shape[:2]:
        raise ValueError('Five calibrated categorical predictions per position')
    hit = p.gather(2,y[...,None]).squeeze(2)
    tp = p.new_zeros(5,18).scatter_add_(1,y,hit)
    gt = p.new_zeros(5,18).scatter_add_(1,y,torch.ones_like(hit))
    log_j = tp[:,:17].clamp_min(1.e-8).log()-(gt+p.sum(1)-tp)[:,:17].clamp_min(1.).log()
    present = gt[:,:17]>0
    return (-hit.clamp_min(1.e-8).log().mean(1)-
            (log_j*present).sum(1)/present.sum(1).clamp_min(1)).mean()


class Choice(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS or arm in LEGACY:
            raise ValueError('Unknown shared readout')
        self.arm = arm
        self.routes = nn.Parameter(torch.zeros(5,4))
        self.bias = nn.Parameter(torch.zeros(18))
        self.weight = nn.Parameter(torch.zeros(2,4,11),requires_grad=arm!='plain')

    def coefficients(self):
        t = torch.arange(5,device=self.bias.device,dtype=self.bias.dtype)/4.
        w = self.weight[0]+self.weight[1]*t[:,None,None]
        return self.routes.softmax(-1),self.bias.exp(),w

    def forward(self,votes,prior):
        if votes.ndim!=4 or votes.shape[0]!=5 or votes.shape[-2:]!=(4,18):
            raise ValueError('Expected five times and four sources')
        r,bias,weight = self.coefficients()
        p = normalize(votes.float())
        if self.arm=='plain':
            value = p
        else:
            x = p.sqrt()
            b = x[:,:,[1,0,3,2]]
            y = x[:,:,[2,3,0,1]]
            w = weight[:,None,:,:,None].unbind(3)
            z = w[0]*x+w[1]*b+w[2]*(x*b)+w[3]*y+w[4]*(x*y)+w[5]*x[...,17:]
            if self.arm!='blind':
                if prior is None or prior.shape!=(*p.shape[:2],2,17):
                    raise ValueError('Expected current image evidence in both coordinates')
                q = prior.float()[:,:,[0,0,1,1]]
                g = q.square().sum(-1,keepdim=True).sqrt()
                if self.arm!='coverage':
                    a = F.pad(q,(0,1))
                    z = z+a*(w[6]+w[7]*x+w[8]*b)
                z = z+g*(w[9]+w[10]*x)
            value = p*(4.*torch.tanh(z*.25)).exp()
        return normalize((value*r[:,None,:,None]).sum(2)*bias)
