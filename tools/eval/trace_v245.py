"""Sufficient statistics of a lifted semantic measure, before time transport.

Store 17 class masses and three geometric statistics per coarse 3D cell.
Site selection and accumulation use only the current image and calibration.
Missing history, rays outside the volume, and unsupported cells are neutral.
"""
import torch
from torch import nn
from tools.eval import ownership_v221 as o

GROUP = (0,0,2,1,1,1,2,2,0,1,1,0,0,0,0,0,0,3)
MODES = ('base','temperature','geometry','independent','paired','reverse','roll','only_prior')


def compact(ids,factor):
    """Flattened XYZ -> flattened coarse XYZ without transposing X and Y."""
    if factor not in (1,2,4,8):
        raise ValueError('Factor must divide every spatial axis')
    x,y,z = ids//3200,(ids//16)%200,ids%16
    return ((x//factor)*(200//factor)+y//factor)*(16//factor)+z//factor


def reduce(p,physical,location,z,a,mode,factor=2):
    """Aggregate class mass, total mass, mass beyond each site and coverage."""
    if (mode not in MODES or p.shape!=location.shape or physical.shape!=p.shape
            or p.ndim!=2 or len(p)!=len(z) or a.shape!=p.shape or location.dtype!=torch.long):
        raise ValueError('Unregistered depth and semantic tensors')
    plan = o.assign(p,physical,a,z,mode if mode in ('independent','reverse') else 'paired')
    # Use original depth tails. A point beyond the grid can still indicate
    # that a nearer *physical* location was traversed by the ray.
    beyond = (1.-p.cumsum(1)).clamp(0.,1.)
    ray,depth = torch.where(physical)
    pos = compact(location[ray,depth],factor)
    joint = plan.joint(ray,depth).clamp_min(0.)
    mass = plan.mass[ray,depth]
    fields = torch.cat([joint,mass[:,None],beyond[ray,depth,None],torch.ones_like(mass[:,None])],1)
    cell = fields.new_zeros((640000//factor**3,20)).index_add_(0,pos,fields)
    # A unit of background evidence makes empty or very weak support neutral.
    denom = 1.+cell[:,17:18]
    return torch.cat([(cell[:,:17]/denom).sqrt(),cell[:,17:].log1p()],1)


def gather(now,old,maps,ids,factor):
    """Exactly the four pre-transport origins used by selected_votes."""
    if maps.shape!=(5,3,40000) or ids.ndim!=2 or ids.size(0)!=5 or now.shape!=old.shape:
        raise ValueError('Expected one window, four paths, five horizons')
    slots = maps[:,:2].gather(2,(ids//16)[:,None].expand(-1,2,-1)).long()
    a,b = (slots*16+(ids%16)[:,None]).unbind(1)
    def take(x,site):
        return x[compact(site.clamp_min(0),factor)]*(site>=0)[...,None]
    return torch.stack([take(now,a),take(old,b),take(now,ids),take(old,ids)],2)


class Evidence(nn.Module):
    """A single observation adjustment shared across cameras and horizons.

    The spatial posterior and its observation are combined only once. The
    *same* corrected distribution then supplies both temporal paths.
    """
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unknown treatment')
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(6,4))
        self.register_buffer('group',torch.tensor(GROUP))
        use = [mode not in ('base','only_prior')]+[mode not in ('base','temperature','only_prior')]*3
        use += [mode not in ('base','temperature','geometry')]*2
        self.register_buffer('active',torch.tensor(use,dtype=torch.float32))
        self.register_buffer('role',torch.nn.functional.one_hot(self.group[:17],4).float())

    def forward(self,votes,trace):
        if votes.shape[-1]!=18 or trace.shape!=(*votes.shape[:-1],20):
            raise ValueError('Need a matched observation at each path origin')
        w = (2.*torch.tanh(self.weight/2.))*self.active[:,None]
        u = votes.float().reshape(-1,18)
        e = trace.float().reshape(-1,20)
        q = e[:,:17]
        by_group = (q.square()@self.role).sqrt()
        delta = (e[:,17:]@w[1:4]+by_group*w[4]).index_select(1,self.group)
        change = .5*w[0].index_select(0,self.group)*u.clamp_min(1.e-7).log()
        change = change + torch.nn.functional.pad(q,(0,1))*w[5].index_select(0,self.group)
        # Zero remains zero. Like the time head, normalize at each origin.
        out = u*(delta+change).clamp(-16.,16.).exp()
        return (out/out.sum(1,keepdim=True).clamp_min(1.e-20)).view_as(votes)

    def volume(self,raw,trace,factor):
        if raw.shape!=(200,200,16,18):
            raise ValueError('Unexpected dense geometry')
        ids = torch.arange(640000,device=raw.device)
        p = raw.softmax(-1).reshape(-1,18)
        return self(p,trace[compact(ids,factor)]).view_as(raw).half().contiguous()
