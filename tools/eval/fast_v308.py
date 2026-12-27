"""Single RGB scatter for camera-specific near/far detail and conserved channel budgets."""
import torch
import triton
import triton.language as tl
from tools.eval import fast_v278 as base

ev,o = base.evidence,base.o


@triton.jit
def _categorize(P,XYZ,Code,Support,Cell):
    ray = tl.program_id(0)
    d = tl.arange(0,128)
    c = tl.arange(0,32)
    slot = (ray//704*88+d)*704+ray%704
    live = d<88
    x = tl.load(XYZ+3*slot,live,50.)
    y = tl.load(XYZ+3*slot+1,live,50.)
    z = tl.load(XYZ+3*slot+2,live,50.)
    # Label projection uses scalar division by .4. Native RGB indexing
    # uses a tensor grid width. Do not transfer a feature across a seam.
    a = tl.floor((x+40.)*2.5).to(tl.int32)
    b = tl.floor((y+40.)*2.5).to(tl.int32)
    u = tl.floor((z+1.)*2.5).to(tl.int32)
    inside = live&(a>=0)&(a<200)&(b>=0)&(b<200)&(u>=0)&(u<16)
    same = inside&(a==tl.div_rn(x+40.,.4).to(tl.int32))&(b==tl.div_rn(y+40.,.4).to(tl.int32))
    tl.store(Support+ray*88+d,same,live)
    p = tl.load(P+ray*88+d,live,0.)
    rank = tl.minimum(1.,tl.maximum(-1.,2.*tl.cumsum(p,0)-p-1.))
    middle = 1.-rank*rank
    density = tl.log(1.+88.*p)*0.2227848098240302
    h = tl.minimum(1.,tl.maximum(-1.,(z-2.2)/3.2))
    ptr = Code+ray*102+c
    logits = tl.load(ptr,c<17,0.)[None,:]+rank[:,None]*tl.load(ptr+17,c<17,0.)[None,:]
    logits += middle[:,None]*tl.load(ptr+34,c<17,0.)[None,:]
    logits += density[:,None]*tl.load(ptr+51,c<17,0.)[None,:]
    logits += h[:,None]*tl.load(ptr+68,c<17,0.)[None,:]
    logits += (h*h)[:,None]*tl.load(ptr+85,c<17,0.)[None,:]
    logits = tl.where(c[None,:]<17,logits,-float('inf'))
    score = tl.exp(logits-tl.max(logits,1)[:,None])
    amount = (p/tl.sum(score,1))[:,None]*score
    where = a//2*800+b//2*8+u//2
    tl.atomic_add(Cell+where[:,None]*17+c[None,:],amount,inside[:,None]&(c[None,:]<17),sem='relaxed')


@triton.jit
def _divide(a,b):
    return a/tl.where(b>0.,b,1.)


@triton.jit
def _partition(mass,share):
    # Lanes are ordered from the farthest depth to the nearest.
    cap = tl.sum(mass,0)*share
    used = tl.cumsum(mass,0)-mass
    extra = tl.minimum(mass,tl.maximum(0.,cap-used))-mass*share
    return tl.where((share>0.)&(share<1.),extra,0.)


@triton.jit
def _order(Physical,X,Support,Extra,Local,Visual):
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
    channel = tl.arange(0,64)
    context = tl.load(X+ray[:,None]*64+channel[None,:],ok[:,None],0.)
    center = tl.load(X+i*64+channel)
    delta = tl.sum(coef[:,None]*(context-center[None,:]),0)
    tl.store(Visual+i*64+channel,delta)
    r = 87-d
    idx = i*88+r
    value = tl.load(Physical+idx,d<88,0.)
    keep = tl.load(Support+idx,d<88,0)
    residual = _partition(value,split)
    change = _partition(tl.where(keep!=0,value,0.),split)
    positive = tl.maximum(change,0.)
    negative = tl.maximum(-change,0.)
    up,down = tl.sum(positive,0),tl.sum(negative,0)
    both = tl.minimum(up,down)
    corrected = positive*(both/tl.maximum(up,1.e-20))-negative*(both/tl.maximum(down,1.e-20))
    tl.store(Extra+idx,residual,d<88)
    tl.store(Local+idx,corrected,d<88)


@triton.jit
def _scatter(P,Extra,Local,X,Visual,Preference,Point,Column,Length,Grid,B:tl.constexpr):
    start = tl.program_id(0)*B
    size = tl.load(Length)
    if start<size:
        slot = start+tl.arange(0,B)
        valid = slot<size
        atom = tl.load(Point+slot,valid,0)
        col = tl.load(Column+slot,valid,0)
        p = tl.load(P+atom,valid,0.)
        amount = tl.load(Extra+atom,valid,0.)
        local = tl.load(Local+atom,valid,0.)
        channel = tl.arange(0,64)
        w = tl.load(Preference+channel)
        row = (atom//88)[:,None]*64+channel[None,:]
        x = tl.load(X+row,valid[:,None],0.)
        g = tl.load(Visual+row,valid[:,None],0.)
        value = x*(p[:,None]+local[:,None]*w[None,:])+g*amount[:,None]
        tl.atomic_add(Grid+col[:,None]*64+channel[None,:],value,valid[:,None],sem='relaxed')


@triton.jit
def _unpack(Cell,Output,B:tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0,B)
    k = tl.arange(0,32)
    m = tl.load(Cell+i[:,None]*17+k[None,:],(i[:,None]<80000)&(k[None,:]<17),0.)
    prior = tl.sqrt(m/(1.+tl.sum(m,1))[:,None])
    tl.store(Output+i[:,None]*20+k[None,:],prior,(i[:,None]<80000)&(k[None,:]<20))


def lift(xyz,p,visual,code,beta,weight,keep=False,debug=False):
    """Code contains the actual 2D classifier and five conditional slopes per class."""
    ev.check(xyz,p)
    x = o.flatten(visual).contiguous()
    if (x.shape!=(4224,64) or code.shape!=(4224,102) or beta.shape!=(64,) or weight.shape!=(2,4)
            or any(v.device!=p.device or v.dtype!=p.dtype or not v.is_contiguous() for v in (code,x,beta,weight))):
        raise ValueError('Expected one full six-camera conditional prior')
    length = torch.zeros((),device=p.device,dtype=torch.int32)
    point = length.new_empty(p.numel())
    column = torch.empty_like(point)
    physical = torch.empty_like(p)
    scale = p.new_empty((2,4224))
    base._admit[(4224,)](p,xyz,physical,point,column,scale,length,num_warps=4)
    cell = p.new_zeros((80000,17))
    support = p.new_empty(p.shape,dtype=torch.uint8)
    _categorize[(4224,)](p,xyz,code,support,cell,num_warps=4,enable_fp_fusion=False)
    shift = torch.empty_like(cell)
    ev._adjust[(1250,)](cell,weight,shift,64,num_warps=4)
    cue = None
    if keep or debug:
        cue = p.new_empty((80000,20),dtype=torch.float16)
        _unpack[(1250,)](cell,cue,64,num_warps=4)
    extra,local,context = torch.empty_like(p),torch.empty_like(p),torch.empty_like(x)
    _order[(4224,)](physical,x,support,extra,local,context,num_warps=4)
    bev = x.new_zeros((40000,64))
    block = 32
    _scatter[(triton.cdiv(p.numel(),block),)](p,extra,local,x,context,beta,point,column,length,bev,block,num_warps=4)
    total = scale.sum(1)
    bev.mul_(total[0]/total[1].clamp_min(1.e-20))
    result = bev.reshape(1,200,200,64).permute(0,3,1,2)
    if debug:
        return result,shift,cue,physical,extra,local,support
    return result,shift,cue
