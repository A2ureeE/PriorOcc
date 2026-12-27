"""Streaming near/far appearance redistribution with a single sparse BEV scatter.

The current image is the only source of relative depth ranks. Kinematic
history and learned time coefficients are handled by the caller.
"""
import torch
import triton
import triton.language as tl
from tools.eval import fast_v250 as evidence, ownership_v221 as o


@triton.jit
def _admit(P,XYZ,Physical,Point,Column,Scale,Length):
    # Projection follows the FP32 native interval convention, including
    # contextual contributions immediately below the physical volume.
    i = tl.program_id(0)
    d = tl.arange(0,128)
    valid = d<88
    atom = i*88+d
    pos = (i//704*88+d)*704+i%704
    p = tl.load(P+atom,valid,0.)
    x = tl.load(XYZ+pos*3,valid,50.)
    y = tl.load(XYZ+pos*3+1,valid,50.)
    z = tl.load(XYZ+pos*3+2,valid,50.)
    ix = tl.div_rn(x+40.,.4).to(tl.int32)
    iy = tl.div_rn(y+40.,.4).to(tl.int32)
    iz = tl.div_rn(z+1.,6.4).to(tl.int32)
    live = valid&(ix>=0)&(ix<200)&(iy>=0)&(iy<200)&(iz==0)
    below = live&(z< -1.)
    low = tl.where(below,p,-1.)
    one = tl.argmax(low,0)
    two = tl.argmax(tl.where(d==one,-1.,low),0)
    take = live&((~below)|(d==one)|(d==two))
    inside = take&(x>=-40.)&(x<40.)&(y>=-40.)&(y<40.)&(z>=-1.)&(z<5.4)
    tl.store(Physical+atom,tl.where(inside,p,0.),valid)
    tl.store(Scale+i,tl.sum(tl.where(live,p,0.),0))
    tl.store(Scale+4224+i,tl.sum(tl.where(take,p,0.),0))
    present = take.to(tl.int32)
    start = tl.atomic_add(Length,tl.sum(present,0),sem='relaxed')
    slot = start+tl.cumsum(present,0)-1
    tl.store(Point+slot,atom,take)
    tl.store(Column+slot,iy*200+ix,take)


@triton.jit
def _divide(a,b):
    return a/tl.where(b>0.,b,1.)


@triton.jit
def _order(Physical,X,Class,Extra,Visual,KEEP:tl.constexpr):
    i = tl.program_id(0)
    d = tl.arange(0,128)
    mass = tl.load(Physical+i*88+d,d<88,0.)
    budget = tl.sum(mass,0)
    u = _divide(mass,budget)
    rank = tl.minimum(1.,tl.maximum(0.,tl.cumsum(u,0)-u*.5))
    near = tl.arange(0,16)
    dx = near%3-1
    dy = near//3-1
    row = i%704//44+dy
    col = i%44+dx
    ok = (near<9)&(row>=0)&(row<16)&(col>=0)&(col<44)
    ray = i+dy*44+dx
    src = tl.load(Physical+ray[:,None]*88+d[None,:],ok[:,None]&(d[None,:]<88),0.)
    m = tl.sum(src,1)
    far = tl.minimum(1.,tl.maximum(0.,_divide(tl.sum(src*rank[None,:],1),m)))
    weight = _divide(m,tl.sum(m,0))
    hi = weight*far
    lo = weight*(1.-far)
    a = tl.sum(hi,0)
    b = tl.sum(lo,0)
    split = tl.minimum(1.,tl.maximum(0.,_divide(a,a+b)))
    live = (split>0.)&(split<1.)
    coef = tl.where(live,_divide(hi,a)-_divide(lo,b),0.)
    if KEEP:
        c = tl.arange(0,32)
        q = tl.load(Class+ray[:,None]*17+c[None,:],ok[:,None]&(c[None,:]<17),0.)
        target = tl.load(Class+i*17+c,c<17,0.)
        ref = tl.sum(q*weight[:,None],0)
        identity = _divide(tl.minimum(ref,target),ref)
        coef *= tl.minimum(1.,tl.sum(q*identity[None,:],1))
    channels = tl.arange(0,64)
    context = tl.load(X+ray[:,None]*64+channels[None,:],ok[:,None],0.)
    center = tl.load(X+i*64+channels)
    delta = tl.sum(coef[:,None]*(context-center[None,:]),0)
    tl.store(Visual+i*64+channels,delta)
    # Ordered far allocation, with exclusive prefix accumulated in reverse.
    r = 87-d
    value = tl.load(Physical+i*88+r,d<88,0.)
    prev = tl.load(Physical+i*88+r+1,(d>0)&(d<88),0.)
    used = tl.cumsum(prev,0)
    high = tl.minimum(value,tl.maximum(0.,split*budget-used))
    extra = tl.where(live,high-value*split,0.)
    tl.store(Extra+i*88+r,extra,d<88)


@triton.jit
def _pool(P,Extra,X,Visual,Point,Column,Length,Grid,B:tl.constexpr):
    start = tl.program_id(0)*B
    size = tl.load(Length)
    if start<size:
        slot = start+tl.arange(0,B)
        valid = slot<size
        atom = tl.load(Point+slot,valid,0)
        col = tl.load(Column+slot,valid,0)
        p = tl.load(P+atom,valid,0.)
        amount = tl.load(Extra+atom,valid,0.)
        channel = tl.arange(0,64)
        row = (atom//88)[:,None]*64+channel[None,:]
        x = tl.load(X+row,valid[:,None],0.)
        g = tl.load(Visual+row,valid[:,None],0.)
        value = x*p[:,None]+g*amount[:,None]
        tl.atomic_add(Grid+col[:,None]*64+channel[None,:],value,valid[:,None],sem='relaxed')


def lift(xyz,p,visual,classes=None,debug=False):
    """Single six-camera FP32 aggregation. Never read a fitted ray schedule."""
    evidence.check(xyz,p)
    x = o.flatten(visual).contiguous()
    if x.shape!=(4224,64) or x.dtype!=p.dtype or x.device!=p.device:
        raise ValueError('One appearance vector per image cell')
    if classes is not None and (classes.shape!=(4224,17) or classes.dtype!=p.dtype or classes.device!=p.device):
        raise ValueError('Unregistered image probabilities')
    length = torch.zeros((),device=p.device,dtype=torch.int32)
    point = length.new_empty(p.numel())
    column = torch.empty_like(point)
    physical = torch.empty_like(p)
    scale = p.new_empty((2,4224))
    _admit[(4224,)](p,xyz,physical,point,column,scale,length,num_warps=4)
    delta = torch.empty_like(p)
    context = torch.empty_like(x)
    source = p if classes is None else classes.contiguous()
    _order[(4224,)](physical,x,source,delta,context,classes is not None,num_warps=4)
    bev = x.new_zeros((40000,64))
    block = 32
    _pool[(triton.cdiv(p.numel(),block),)](p,delta,x,context,point,column,length,bev,block,num_warps=4)
    total = scale.sum(1)
    bev.mul_(total[0]/total[1].clamp_min(1.e-20))
    result = bev.reshape(1,200,200,64).permute(0,3,1,2)
    if debug:
        return result,physical,delta,context
    return result
