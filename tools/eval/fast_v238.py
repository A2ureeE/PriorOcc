"""Inference-only projection. Compact per-ray quadrature and one sparse scatter.

For a six-view observation do the address test and mass reductions on the
device. The two roles share a fixed number of bins. The paired path uses
the same predictor weights as compare_v236 and never queries past labels.
"""
import torch
import triton
import triton.language as tl
from tools.eval import space_v211 as space, ownership_v221 as o

PLAIN = ('plain1','plain2','plain4','plain8')
ARMS = ('native','top2','all_restore','inverse8','spread8','balanced8',*PLAIN)


@triton.jit
def _barycentric(w,slots,idx,J:tl.constexpr):
    # Equal-mass quantiles. Integrate every occupied overlap directly.
    # Subtracting two nearly equal prefix moments would be less accurate
    # for the low-mass class of a near-unimodal ray.
    cdf = tl.cumsum(w,0)
    total = tl.max(cdf,0)
    step = total/tl.maximum(slots,1)
    j = tl.arange(0,J)
    end = tl.where(j+1==slots,total,(j+1)*step)
    start = j*step
    share = tl.maximum(0.,tl.minimum(end[:,None],cdf[None,:]) -
                       tl.maximum(start[:,None],(cdf-w)[None,:]))
    amount = tl.where(j<slots,end-start,0.)
    raw = tl.sum(share*idx[None,:],1)/tl.maximum(tl.sum(share,1),1.e-30)
    centre = tl.maximum(0.,tl.minimum(raw,87.))
    # Positive atoms bracket the centroid even on disconnected supports.
    ok = w>0
    left = tl.max(tl.where(ok[None,:] & (idx[None,:]<=centre[:,None]),idx[None,:],-1),1)
    right = tl.min(tl.where(ok[None,:] & (idx[None,:]>=centre[:,None]),idx[None,:],88),1)
    low = tl.where(left<0,right,left)
    high = tl.where(right>87,low,right)
    frac = tl.maximum(0.,tl.minimum((centre-low)/tl.maximum(high-low,1),1.))
    a = tl.where(idx[None,:]==low[:,None],(amount*(1.-frac))[:,None],0.)
    b = tl.where(idx[None,:]==high[:,None],(amount*frac)[:,None],0.)
    return tl.sum(a+b,0)


@triton.jit
def _spread(w,i):
    mean = tl.sum(w*i,0)/tl.maximum(1.e-20,tl.sum(w,0))
    moment = tl.sum(w*(i-mean)*(i-mean),0)
    return tl.where(moment>0.,tl.exp2(tl.log2(tl.maximum(moment,1.e-38))*(1./3.)),0.)


@triton.jit
def _compact(P,XYZ,Source,Fraction,Ray,Column,Mass,Scale,Length,Check,
             R:tl.constexpr,HW:tl.constexpr,D:tl.constexpr,B:tl.constexpr,
             ARM:tl.constexpr,DEBUG:tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0,B)
    original = (i//HW*D+j)*HW+i%HW
    ok = j<D
    w = tl.load(P+i*D+j,ok,0.)
    x = tl.load(XYZ+3*original,ok,50.)
    y = tl.load(XYZ+3*original+1,ok,50.)
    z = tl.load(XYZ+3*original+2,ok,50.)
    dx = tl.div_rn(x+40.,0.4).to(tl.int32)
    dy = tl.div_rn(y+40.,0.4).to(tl.int32)
    dz = tl.div_rn(z+1.,6.4).to(tl.int32)
    live = ok & (dx>=0)&(dx<200)&(dy>=0)&(dy<200)&(dz==0)
    physical = live & (x>=-40.)&(x<40.)&(y>=-40.)&(y<40.)&(z>=-1.)&(z<5.4)
    below = live & (z< -1.)
    if ARM=='native':
        take = live
    else:
        low = tl.where(below,w,-1.)
        first = tl.argmax(low,0)
        second = tl.argmax(tl.where(j==first,-1.,low),0)
        take = live & ((~below)|(j==first)|(j==second))
    tl.store(Scale+i,tl.sum(tl.where(live,w,0.),0))
    tl.store(Scale+R+i,tl.sum(tl.where(take,w,0.),0))
    mass = tl.where(take,w,0.)
    valid_w = tl.where(physical,w,0.)
    if (ARM=='inverse8') | (ARM=='spread8') | (ARM=='balanced8'):
        score = tl.load(Source+i*D+j,ok,0.)
        q = tl.load(Fraction+i)
        denom = tl.sum(valid_w,0)
        avg = tl.minimum(1.,tl.maximum(0.,tl.sum(valid_w*score,0)/tl.where(denom>0,denom,1.)))
        num = tl.where(q<=avg,q,1.-q)
        norm = tl.where(q<=avg,avg,1.-avg)
        gain = num/tl.where(norm>0.,norm,1.)
        m = tl.minimum(valid_w,tl.maximum(0.,valid_w*q+valid_w*(score-avg)*gain))
        b = valid_w-m
        if ARM=='balanced8':
            slots = tl.full((),4,tl.int32)
        else:
            u = _spread(m,j)
            v = _spread(b,j)
            slots = tl.minimum(7,tl.maximum(1,(.5+8.*u/tl.maximum(u+v,1.e-20)).to(tl.int32)))
            slots = tl.where(u+v>0.,slots,4)
            if ARM=='inverse8':
                slots = 8-slots
            slots = tl.where(tl.sum(m,0)>0.,slots,0)
            slots = tl.where(tl.sum(b,0)>0.,slots,8)
        thin = _barycentric(m,slots,j,8)+_barycentric(b,8-slots,j,8)
        mass = tl.where(physical,thin,mass)
    elif (ARM=='plain4') | (ARM=='plain8') | (ARM=='plain1') | (ARM=='plain2'):
        if ARM=='plain4':
            thin = _barycentric(valid_w,4,j,4)
        elif ARM=='plain8':
            thin = _barycentric(valid_w,8,j,8)
        elif ARM=='plain2':
            thin = _barycentric(valid_w,2,j,2)
        else:
            thin = _barycentric(valid_w,1,j,1)
        mass = tl.where(physical,thin,mass)
    if DEBUG:
        tl.store(Check+i*D+j,mass,ok)
    keep = take & (mass>0.)
    count = keep.to(tl.int32)
    offset = tl.atomic_add(Length,tl.sum(count,0),sem='relaxed')
    pos = tl.cumsum(count,0)+offset-1
    tl.store(Ray+pos,i,keep)
    tl.store(Column+pos,dy*200+dx,keep)
    tl.store(Mass+pos,mass,keep)


@triton.jit
def _pool(Ray,Column,Mass,Length,X,Grid,B:tl.constexpr):
    s = tl.program_id(0)*B
    size = tl.load(Length)
    if s<size:
        idx = s+tl.arange(0,B)
        use = idx<size
        src = tl.load(Ray+idx,use,0)
        col = tl.load(Column+idx,use,0)
        p = tl.load(Mass+idx,use,0.)
        channels = tl.arange(0,64)
        value = tl.load(X+src[:,None]*64+channels[None,:],use[:,None],0.)
        tl.atomic_add(Grid+col[:,None]*64+channels[None,:],value*p[:,None],
                      use[:,None],sem='relaxed')


def compact(xyz,p,source,fraction,arm,debug=False):
    if (xyz.shape!=(6,88,16,44,3) or p.shape!=xyz.shape[:-1] or not p.is_cuda
            or arm not in ARMS or xyz.dtype!=torch.float32 or p.dtype!=torch.float32
            or not xyz.is_contiguous() or xyz.device!=p.device):
        raise ValueError('Expected a contiguous FP32 six-view frustum and registered weights')
    w = o.flatten(p).contiguous()
    if arm in ('inverse8','spread8','balanced8'):
        if (source.shape!=w.shape or fraction.shape!=(4224,) or
                any(x.device!=w.device or x.dtype!=w.dtype for x in (source,fraction))):
            raise ValueError('Missing semantic prior')
        source,fraction = source.contiguous(),fraction.contiguous()
    else:
        source,fraction = w,w
    length = torch.zeros((),device=p.device,dtype=torch.int32)
    ray = length.new_empty(w.numel())
    column = torch.empty_like(ray)
    mass = w.new_empty(w.numel())
    scale = w.new_empty(2,len(w))
    check = torch.empty_like(w) if debug else mass
    _compact[(4224,)](w,xyz,source,fraction,ray,column,mass,scale,length,check,
                       len(w),704,88,128,arm,debug,num_warps=4)
    ratio = None
    if arm not in ('native','top2'):
        total = scale.sum(1)
        ratio = total[0]/total[1].clamp_min(1.e-20)
    return (ray,column,mass,length),ratio,check if debug else None


def scatter(visual,sites,ratio):
    context = o.flatten(visual).contiguous()
    if context.shape!=(4224,64) or context.dtype!=torch.float32:
        raise ValueError('A 64-D context per ray is required')
    image = context.new_zeros((40000,64))
    block = 32
    _pool[(triton.cdiv(sites[0].numel(),block),)](*sites,context,image,block,num_warps=4)
    if ratio is not None:
        image.mul_(ratio)
    return image.reshape(1,200,200,64).permute(0,3,1,2)


def inputs(model,prior,x,k,e,arm):
    xyz = space.frustum(k,e)
    p,v = space.distributions(model,x)
    a,q = None,None
    if arm in ('inverse8','spread8','balanced8'):
        direction = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
        z,s = prior.rows(o.flatten(x),direction)
        idx = torch.arange(17,device=x.device)
        group = ((idx>=2)&(idx<=7))|(idx==9)|(idx==10)
        a = s.sigmoid()
        q = (z.softmax(1)*group).sum(1).clamp(0.,1.)
    return xyz,p,v,a,q


@torch.inference_mode()
def project(model,prior,x,k,e,arm):
    xyz,p,v,a,q = inputs(model,prior,x,k,e,arm)
    sites,ratio,_ = compact(xyz,p,a,q,arm)
    return scatter(v,sites,ratio)
