"""One pre-lift categorical function of image features and physical depth."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from tools.eval import trace_v245 as old

C,D,FIELDS = 17,88,5
MODES = ('flat','range','height','displaced','clear','roll')
PAIRING = ('joint','independent','reverse','image')


def shift(v):
    if v.ndim!=2 or len(v)%4224:
        raise ValueError('Expected six complete images per frame')
    return v.reshape(-1,16,44,v.size(1)).roll(22,2).reshape_as(v)


def columns(indices):
    # Rotate within each 44-column row. No neighboring camera or row.
    return indices//44*44+(indices%44+22)%44


def coordinates(p,slope,origin,kind):
    """The ray CDF and one affine metric coordinate. No class-specific constants."""
    if (kind not in MODES or p.ndim!=2 or p.size(1)!=D or slope.shape!=(len(p),)
            or origin.shape!=(len(p),)):
        raise ValueError('Unregistered image rays')
    r = (2.*p.cumsum(1)-p-1.).clamp(-1.,1.)
    t = torch.arange(D,device=p.device,dtype=p.dtype)
    if kind=='range':
        h = (2.*t/float(D-1)-1.)[None].expand_as(p)
    else:
        z = slope[:,None]*(1.+.5*t[None])+origin[:,None]
        h = ((z-2.2)/3.2).clamp(-1.,1.)
    value = torch.stack((r,1.-r.square(),torch.log1p(D*p)/math.log(D+1.),h,h.square()),-1)
    if kind=='flat':
        # No dependence on queried depth, same parameters as the other arms.
        return (p[:,:,None]*value).sum(1,keepdim=True).expand_as(value)
    return value


class Prior(nn.Module):
    def __init__(self,kind='height'):
        super().__init__()
        if kind not in MODES:
            raise ValueError('Unknown image prior')
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(259,96),nn.SiLU(),nn.Linear(96,(FIELDS+1)*C))

    def parameters_at(self,image,direction):
        if image.shape!=(len(direction),256) or direction.shape!=(len(image),3):
            raise ValueError('Unregistered encoder features')
        x = torch.cat([F.layer_norm(image.float(),(256,)),4.*direction.float()],1)
        raw = self.net(x).float()
        return raw[:,:C],raw[:,C:].reshape(-1,FIELDS,C)

    def field(self,image,direction,origin,p):
        z,a = self.parameters_at(image,direction)
        features = coordinates(p,direction[:,2],origin,self.kind)
        return z,a,features


def evaluate(z,a,phi,i,d):
    """Only process queried points, without a complete ray x depth x class field."""
    if i.shape!=d.shape or i.ndim!=1:
        raise ValueError('Unpaired queries')
    local = phi[i,d]
    return z[i]+torch.bmm(local[:,None,:],a[i]).squeeze(1)


def reverse_mass(p,valid,rows,bins,joint):
    """Reflect cumulative mass intervals. Used only for the order ablation.

    Evaluating the antiderivative at S-cumsum(m) preserves both marginals,
    including unequal bin widths and invisible holes in the physical grid.
    """
    w = p.double()*valid
    total = w.sum(1,keepdim=True)
    edges = F.pad(w.cumsum(1),(1,0))
    masses = joint.new_zeros((*p.shape,C),dtype=torch.float64)
    masses[rows,bins] = joint.double()
    prefix = F.pad(masses.cumsum(1),(0,0,1,0))
    points = (total-edges).clamp_min(0.).contiguous()
    lo = (torch.searchsorted(edges.contiguous(),points,right=True)-1).clamp(0,p.size(1)-1)
    r = torch.arange(len(p),device=p.device)[:,None]
    width = w[r,lo]
    delta = (points-edges[r,lo]).clamp_min(0.)
    portion = torch.where(width>0.,(delta/width.clamp_min(1.e-30)).clamp_max(1.),0.)
    integrated = prefix[r,lo]+portion[:,:,None]*masses[r,lo]
    flipped = integrated[:,:-1]-integrated[:,1:]
    return flipped[rows,bins].clamp_min(0.).to(joint.dtype)


def joint(prior,image,direction,origin,p,valid,mode='joint',check=False):
    if mode not in PAIRING or p.shape!=valid.shape or valid.dtype!=torch.bool:
        raise ValueError('Unregistered geometry')
    if prior.kind=='displaced':
        image = shift(image)
    z,a,phi = prior.field(image,direction,origin,p)
    i,d = torch.where(valid)
    w = p[i,d,None]
    if mode=='image':
        return i,d,w*z.softmax(1)[i]
    q = evaluate(z,a,phi,i,d).softmax(1)
    value = w*q
    if mode!='joint' or check:
        mean = p.new_zeros((len(p),C)).index_add_(0,i,value)
    if mode=='independent':
        total = (p*valid).sum(1,keepdim=True)
        value = w*(mean/total.clamp_min(1.e-30))[i]
    elif mode=='reverse':
        value = reverse_mass(p,valid,i,d,value)
    if check:
        torch.testing.assert_close(value.sum(1),w[:,0],rtol=1.e-4,atol=1.e-6)
        torch.testing.assert_close(p.new_zeros((len(p),C)).index_add_(0,i,value),mean,rtol=1.e-4,atol=2.e-6)
    return i,d,value


def aggregate(p,site,i,d,value,factor=2):
    idx = old.compact(site[i,d],factor)
    w = p[i,d]
    distance = 1.-p.cumsum(1)
    packed = torch.cat([value,w[:,None],distance[i,d,None].clamp_min(0.),torch.ones_like(w[:,None])],1)
    cell = value.new_zeros((640000//factor**3,20)).index_add_(0,idx,packed)
    return torch.cat([(cell[:,:17]/(1.+cell[:,17:18])).clamp_min(0.).sqrt(),cell[:,17:].log1p()],1)
