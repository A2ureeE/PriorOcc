"""Ablate the low visual context without admitting a spurious semantic surface."""
from typing import NamedTuple

import torch

from tools.eval import space_v211 as space

# All sparse policies have the same number of accepted addresses, including the two-slot baseline.
SPARSE = ('top2','two','energy','semantic','anti','row','shift')
DENSE = ('native','drop','rotate','reverse','flat','gap','covered','ground','other','wrong')
MODES = (*DENSE,*SPARSE)
CAP = 8


def matrix(x):
    return x.movedim(1,-1).reshape(-1,x.shape[1])


def raster(x, shape):
    n,d,h,w = shape
    return x.reshape(n,h,w,d).movedim(-1,1).contiguous()


def lower(xyz):
    """The exact single-slab forward rule, including x/y truncation, restricted to z below -1."""
    units = (xyz-xyz.new_tensor([-40.,-40.,-1.]))/xyz.new_tensor([.4,.4,6.4])
    x,y,z = units.long().unbind(-1)
    return (x >= 0)&(x < 200)&(y >= 0)&(y < 200)&(z == 0)&(xyz[...,2] < -1.)


def slopes(values,total):
    """E(k)−E(k+1) for the individually optimal k-site approximation with exact total mass."""
    if values.ndim != 2 or values.shape[1] < 2 or total.shape != values.shape[:1]:
        raise ValueError('Expected a list of sorted nonnegative masses per ray')
    k = torch.arange(1,values.shape[1],device=values.device,dtype=values.dtype)[None]
    residual = (total[:,None]-values.cumsum(1)[:,:-1]).clamp_min(0.)
    return (residual + k*values[:,1:]).square()/(k*(k+1))


def allocation(values,total,count,importance):
    """One site per covered ray. Spend as many extra sites as a uniform two-site policy."""
    bound = values.shape[1]
    if count.shape != total.shape or importance.shape != total.shape:
        raise ValueError('Need one count and priority per ray')
    k = torch.arange(1,bound,device=values.device)[None]
    valid = count[:,None] > k
    gain = slopes(values,total)*importance[:,None]
    # Magnitudes are non-increasing on each ray. For tied equal scores, any k with the same
    # number of chosen increments has the same cost. Count increments and take prefixes.
    flat = gain.masked_fill(~valid,-1).flatten()
    order = flat.argsort(descending=True)
    budget = (count >= 2).sum()
    used = torch.arange(flat.numel(),device=order.device) < budget
    extra = torch.empty_like(used).scatter_(0,order,used).view_as(valid).sum(1)
    return (count > 0).long()+extra


class Layout(NamedTuple):
    low: torch.Tensor
    total: torch.Tensor
    count: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor
    energy: torch.Tensor


def layout(prob,visual,low):
    if (prob.shape != low.shape or low.dtype != torch.bool or prob.ndim != 4
            or prob.size(1)<CAP or visual.shape[:1]+visual.shape[2:] != prob.shape[:1]+prob.shape[2:]):
        raise ValueError('Invalid depth probabilities or visual features')
    valid = matrix(low)
    p = matrix(prob)
    count = valid.sum(1)
    total = torch.where(valid,p,0.).sum(1)
    values,indices = p.masked_fill(~valid,-1).topk(CAP,dim=1,sorted=True)
    energy = matrix(visual).square().sum(1)
    return Layout(low,total,count,indices,values.clamp_min(0),energy)


def allocate(plan,mode,ground,row):
    if mode not in SPARSE:
        raise ValueError('Unknown sparse policy')
    if mode in ('top2','two'):
        return plan.count.clamp_max(2)
    priority = plan.energy
    if mode != 'energy':
        if mode == 'row':
            s = row.expand(plan.low.shape[0],*plan.low.shape[2:])
        else:
            s = ground
            if mode == 'anti':
                s = 1.-s
            elif mode == 'shift':
                s = s.roll(s.shape[-1]//2,-1)
        if s.shape != (plan.low.shape[0],*plan.low.shape[2:]):
            raise ValueError('Expected semantic scores at native ray addresses')
        priority = priority*(1.+s.flatten())
    return allocation(plan.values,plan.total,plan.count,priority)


def prune(plan,mode,ground=None,row=None):
    """Retain the heaviest k sites and distribute discarded mass equally among those k."""
    with torch.no_grad():
        k = allocate(plan,mode,ground,row)
    use = torch.arange(CAP,device=k.device)[None] < k[:,None]
    values = torch.where(use,plan.values,0.)
    if mode != 'top2':
        deficit = (plan.total-values.sum(1)).clamp_min(0.)
        values = values + use*(deficit/k.clamp_min(1))[:,None]
    shape = plan.low.shape
    z = torch.zeros((len(k),shape[1]),device=k.device,dtype=values.dtype)
    mask = torch.zeros_like(z,dtype=torch.bool).scatter_(1,plan.indices,use)
    return raster(z.scatter_(1,plan.indices,values),shape),raster(mask,shape)


def one_pass(xyz,prob,visual,mode,ground=None,row=None):
    """Optional end-to-end pooling entry. No dense reference pass or additional spatial tower."""
    if mode == 'native':
        return space.pool(space.locations(xyz),prob,visual)
    if mode == 'drop':
        return space.pool(space.locations(xyz,floor_z=True),prob,visual)
    low = lower(xyz)
    plan = layout(prob,visual,low)
    weights,keep = prune(plan,mode,ground,row)
    sites = space.locations(xyz,keep=(~low | keep))
    return space.pool(sites,torch.where(low,weights,prob),visual)


def subset(sites,mask):
    return space.Sites(sites.depth[mask],sites.ray[mask],sites.column[mask],sites.batches,sites.rays)


def reverse(weights,active):
    """Reflect probability along the retained contiguous low segment of each calibrated ray."""
    mask = matrix(active)
    where = torch.arange(mask.shape[1],device=mask.device)[None]
    lo = torch.where(mask,where,mask.shape[1]).amin(1)
    hi = torch.where(mask,where,-1).amax(1)
    at = (lo+hi)[:,None]-where
    return raster(torch.where(mask,matrix(weights).gather(1,at.clamp(0,mask.shape[1]-1)),0.),weights.shape)


class Output(NamedTuple):
    bev: torch.Tensor
    sites: int
    weights: torch.Tensor
    assigned: torch.Tensor


class Audit:
    """Keep the unmodified output as reference. Alter only the sub-floor part of a single frame."""
    def __init__(self,xyz,prob,visual,ground,row):
        if xyz.shape[:-1]!=prob.shape or len(prob)!=6 or prob.dtype!=torch.float32:
            raise ValueError('Use one FP32 six-camera exposure')
        self.p,self.visual,self.ground,self.row = prob,visual,ground,row
        self.low = lower(xyz)
        all_sites = space.locations(xyz)
        low = self.low.flatten()[all_sites.depth]
        self.below,self.inside = subset(all_sites,low),subset(all_sites,~low)
        self.native = space.pool(all_sites,prob,visual)
        self.base = space.pool(self.inside,prob,visual)
        self.tail = space.pool(self.below,prob,visual)
        self.plan = layout(prob,visual,self.low)
        known = torch.zeros(40000,dtype=torch.bool,device=xyz.device)
        known[self.inside.column] = True
        self.covered = known[self.below.column]

    def apply(self,mode):
        if mode not in MODES:
            raise ValueError('Unknown intervention')
        n = len(self.inside.depth)
        if mode == 'drop':
            return Output(self.base,n,self.p*0.,self.low & False)
        if mode in ('native','rotate'):
            z = self.native if mode=='native' else self.base+self.tail.flip((-1,-2))
            return Output(z,n+len(self.below.depth),self.p*self.low,self.low)
        weights = self.p*self.low
        active = self.low
        sites = self.below
        if mode == 'reverse':
            weights = reverse(weights,self.low)
        elif mode == 'flat':
            value = self.plan.total/self.plan.count.clamp_min(1)
            weights = self.low*value.view(len(self.p),1,*self.p.shape[2:])
        elif mode in SPARSE:
            weights,active = prune(self.plan,mode,self.ground,self.row)
            sites = subset(self.below,active.flatten()[self.below.depth])
        else:
            if mode in ('gap','covered'):
                pick = self.covered if mode == 'covered' else ~self.covered
            else:
                choose = self.ground >= .5
                if mode == 'other':
                    choose = ~choose
                if mode == 'wrong':
                    choose = choose.roll(choose.shape[-1]//2,-1)
                pick = choose.flatten()[self.below.ray]
            sites = subset(self.below,pick)
            active = torch.zeros_like(self.low,memory_format=torch.contiguous_format)
            active.flatten()[sites.depth] = True
            weights = self.p*active
        return Output(self.base+space.pool(sites,weights,self.visual),n+len(sites.depth),weights,active)

    def metrics(self,result):
        z = result.bev-self.native
        weight = matrix(result.weights).sum(1)
        count = matrix(result.assigned).sum(1)
        error = (weight-self.plan.total).abs()
        # The following source probabilities are computed before the optional rotate intervention.
        stats = dict(native_sq=self.native.square().sum(),delta_sq=z.square().sum(),
                     tail_sq=self.tail.square().sum(),strict_sq=self.base.square().sum(),
                     max_decomposition=(self.native-self.base-self.tail).abs().max(),
                     total=self.plan.total.sum(),preserved=weight.sum(),mass_l1=error.sum(),
                     max_error=error.max(),gate_mass=(weight*self.ground.flatten()).sum(),
                     ground_slots=(self.ground.flatten()*count).sum(),
                     supports=(weight>0).sum(),active=(count>0).sum(),
                     l2_per_ray=((matrix(result.weights-self.p*self.low).square().sum(1))
                                 *self.plan.energy).sum())
        return stats
