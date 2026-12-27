"""Sparse historical semantic evidence for a selected camera ray.

No dense depth by class tensor or learned memory. Class-depth transfers use
a common pivot class on a ray. The amount withdrawn at each end can never
exceed its available probability, including when several classes trade with
the same pivot. The only older input is an already predicted spatial volume.
"""
import math
import torch

MODES = ('direct','pooled','trade','opposite','isolated','ego_local','erased')
PIXELS = 6*16*44


def aggregate(x,pixel,count):
    return x.new_zeros((count,x.size(1))).index_add_(0,pixel,x)


def normalized(q,history):
    # log(1 + 17 r) added to the conditional logits, without taking logarithms.
    gain = 17*history
    return (q+q*gain)/(1+(q*gain).sum(1,keepdim=True))


def reassign(q,mass,pixel,count,bins,history,valid,mode):
    """Return new conditional probabilities only. Depth masses stay fixed.

    pooled moves the class prior uniformly in logit space across depths.
    trade/opposite make opposite exchanges on this same pooled distribution.
    isolated reassigns the unmodified current class budget.
    """
    if (mode not in MODES or q.ndim!=2 or q.shape[1]!=17 or q.shape!=history.shape
            or mass.shape!=(len(q),) or bins.shape!=pixel.shape or pixel.shape!=mass.shape
            or valid.shape!=mass.shape or valid.dtype!=torch.bool or count<1):
        raise ValueError('Misaligned residual inputs')
    if mode=='erased':
        return q
    if not len(q):
        return q
    dtype = torch.promote_types(q.dtype,torch.float32)
    q = q.to(dtype)
    prior = history.detach().to(dtype)*valid[:,None]
    if mode in ('direct','ego_local'):
        return normalized(q,prior)
    p = mass[:,None].to(dtype)
    z = bins[:,None].to(dtype)*.5
    stats = aggregate(torch.cat((p,p*z,p*prior),1),pixel,count)
    norm = stats[:,:1].clamp_min(1.e-20)
    base = q if mode=='isolated' else normalized(q,(stats[:,2:]/norm)[pixel])
    if mode=='pooled':
        return base

    # Each non-pivot class c trades only with the most abundant class a.
    # Its per-site capacity w <= q_c, and sum_{c!=a} w <= q_a.
    # Near and far mass lie on opposite sides of the current ray's mean.
    # Taper capacities next to the mean (two metres either side).
    anchor = aggregate((p*base).detach(),pixel,count).argmax(1)[pixel,None]
    a = base.gather(1,anchor)
    span = ((z-(stats[:,1:2]/norm)[pixel])*.5).clamp(-1.,1.)
    cap = (base*(a/torch.maximum(a,1.-a))*span.abs()*valid[:,None]).scatter(1,anchor,0.)
    h = torch.log1p(17*prior)/math.log(18.)
    h = h - h.gather(1,anchor)
    near = span[:,0]<0
    side = pixel+near.long()*count
    amounts = p*cap
    totals = aggregate(torch.cat((amounts,amounts*h),1),side,2*count)
    budget,score = totals.chunk(2,1)
    positive,negative = budget.chunk(2,0)
    far,close = (score/budget.clamp_min(1.e-20)).chunk(2,0)
    # The difference lies in [-2,2]. Exchanged mass has one sign on
    # the far side, the other on the near side. Match the smaller budget.
    move = .5*(far-close)*torch.minimum(positive,negative)
    scale = torch.cat((move,-move),0)/budget.clamp_min(1.e-20)
    delta = cap*scale[side]
    delta = delta.scatter(1,anchor,-delta.sum(1,keepdim=True))
    return base-delta if mode=='opposite' else base+delta


class History:
    """Reproject original surviving sites, with compacted cold-start batches."""
    def __init__(self,mode,previous,rows,prev2cur,*,logits=True):
        n = len(prev2cur)
        if (mode not in MODES or not len(rows) or sorted(set(rows))!=list(rows)
                or min(rows)<0 or max(rows)>=n or tuple(prev2cur.shape)!=(n,4,4)
                or tuple(previous.shape)!=(len(rows),200,200,16,18)):
            raise ValueError('Expected valid history rows with separate previous XYZC predictions')
        self.volume = previous.detach()
        self.mode,self.logits = mode,logits
        dev = previous.device
        lookup = [-1]*n
        for j,i in enumerate(rows):
            lookup[i] = j
        self.source = torch.tensor(lookup,device=dev,dtype=torch.long)
        self.motion = torch.as_tensor(prev2cur,device=dev,dtype=torch.float32)
        self.origin = torch.tensor([-40.,-40.,-1.],device=dev,dtype=torch.float32)
        self.limit = torch.tensor([200,200,16],device=dev,dtype=torch.long)

    @torch.no_grad()
    def gather(self,pixel,xyz):
        batch = pixel//PIXELS
        old = self.source[batch]
        points = xyz.float()
        if self.mode!='ego_local':
            shift = points-self.motion[batch,:3,3]
            points = torch.bmm(shift[:,None,:],self.motion[batch,:3,:3]).squeeze(1)
        idx = ((points-self.origin)/.4).floor().long()
        valid = (old>=0)&((idx>=0)&(idx<self.limit)).all(1)
        x,y,z = (idx*valid[:,None]).unbind(1)
        vals = self.volume[old.clamp_min(0),x,y,z].float()
        r = vals.softmax(-1) if self.logits else vals
        return r[:,:17].masked_fill(~valid[:,None],0.),valid

    def at_sites(self,q,mass,pixel,count,bins,xyz):
        if count!=PIXELS*len(self.source):
            raise ValueError('Each sequence needs six complete camera grids')
        r,valid = self.gather(pixel,xyz)
        return reassign(q,mass,pixel,count,bins,r,valid,self.mode)
