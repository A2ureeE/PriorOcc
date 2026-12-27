"""Six-view inference for the position-scheduled visual lift and 2D evidence.

No 88 x 17 x 64 tensor and no per-site MLP. The visual estimate retains a
fixed eight intervals. Semantic evidence is accumulated at valid 3D sites
before compression, then broadcast to the spatial posterior once per frame.
"""
import torch
import triton
import triton.language as tl

from tools.eval import fast_v238 as old, trace_v245 as tr


@triton.jit
def _mix(P,XYZ,N,A,Ground,Ray,Column,Mass,Scale,Length,Check,
         GROUND:tl.constexpr,DEBUG:tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0,128)
    site = (i//704*88+j)*704+i%704
    ok = j<88
    p = tl.load(P+i*88+j,ok,0.)
    x = tl.load(XYZ+3*site,ok,50.)
    y = tl.load(XYZ+3*site+1,ok,50.)
    z = tl.load(XYZ+3*site+2,ok,50.)
    dx = tl.div_rn(x+40.,.4).to(tl.int32)
    dy = tl.div_rn(y+40.,.4).to(tl.int32)
    dz = tl.div_rn(z+1.,6.4).to(tl.int32)
    live = ok & (dx>=0)&(dx<200)&(dy>=0)&(dy<200)&(dz==0)
    physical = live & (x>=-40.)&(x<40.)&(y>=-40.)&(y<40.)&(z>=-1.)&(z<5.4)
    below = live & (z< -1.)
    if GROUND:
        take = live & ((~below)|(tl.load(Ground+i)<.5))
    else:
        low = tl.where(below,p,-1.)
        first = tl.argmax(low,0)
        second = tl.argmax(tl.where(j==first,-1.,low),0)
        take = live & ((~below)|(j==first)|(j==second))
    tl.store(Scale+i,tl.sum(tl.where(live,p,0.),0))
    tl.store(Scale+4224+i,tl.sum(tl.where(take,p,0.),0))
    n = tl.load(N+i).to(tl.int32)
    a = tl.load(A+i)
    real = tl.where(physical,p,0.)
    w = a*old._barycentric(real,n,j,4)+(1.-a)*old._barycentric(real,8-n,j,8)
    weight = tl.where(physical,w,tl.where(take,p,0.))
    if DEBUG:
        tl.store(Check+i*88+j,weight,ok)
    use = take&(weight>0.)
    count = use.to(tl.int32)
    start = tl.atomic_add(Length,tl.sum(count,0),sem='relaxed')
    pos = tl.cumsum(count,0)+start-1
    tl.store(Ray+pos,i,use)
    tl.store(Column+pos,dy*200+dx,use)
    tl.store(Mass+pos,weight,use)


@triton.jit
def _evidence(P,XYZ,Q,Score,Contrast,Share,Cell,PAIRED:tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0,128)
    k = tl.arange(0,32)
    site = (i//704*88+j)*704+i%704
    valid = j<88
    x = tl.load(XYZ+3*site,valid,50.)
    y = tl.load(XYZ+3*site+1,valid,50.)
    z = tl.load(XYZ+3*site+2,valid,50.)
    # targets_v221 divides by a scalar (PyTorch multiplies by its
    # reciprocal), unlike the tensor grid width in space_v211.locations.
    # A 1-ULP change *before* floor can move a site to another voxel.
    a = tl.floor((x+40.)*2.5).to(tl.int32)
    b = tl.floor((y+40.)*2.5).to(tl.int32)
    d = tl.floor((z+1.)*2.5).to(tl.int32)
    ok = valid&(a>=0)&(a<200)&(b>=0)&(b<200)&(d>=0)&(d<16)
    pos = a//2*800+b//2*8+d//2
    p = tl.load(P+i*88+j,ok,0.)
    classes = tl.load(Q+i*17+k,k<17,0.)
    mass = p[:,None]*classes[None,:]
    if PAIRED:
        score = tl.load(Score+i*88+j,valid,0.)
        q = tl.load(Share+i)
        denom = tl.sum(p,0)
        avg = tl.minimum(1.,tl.maximum(0.,tl.sum(p*score,0)/tl.where(denom>0.,denom,1.)))
        num = tl.where(q<=avg,q,1.-q)
        norm = tl.where(q<=avg,avg,1.-avg)
        scale = num/tl.where(norm>0.,norm,1.)
        delta = p*(score-avg)*scale
        contrast = tl.load(Contrast+i*17+k,k<17,0.)
        mass += delta[:,None]*contrast[None,:]
    tl.atomic_add(Cell+pos[:,None]*17+k[None,:],tl.maximum(mass,0.),
                  ok[:,None] & (k[None,:]<17),sem='relaxed')


@triton.jit
def _adjust(Cell,Weights,Output,B:tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0,B)
    k = tl.arange(0,32)
    src = i[:,None]*17+k[None,:]
    valid = (i[:,None]<80000)&(k[None,:]<17)
    m = tl.load(Cell+src,valid,0.)
    q = tl.sqrt(m/(1.+tl.sum(m,1))[:,None]).to(tl.float16).to(tl.float32)
    small = (k==2)|(k==6)|(k==7)
    cars = ((k>=3)&(k<=5))|(k==9)|(k==10)
    other = (k<17)&(~small)&(~cars)
    u = tl.sqrt(tl.sum(tl.where(small[None,:],q*q,0.),1))
    v = tl.sqrt(tl.sum(tl.where(cars[None,:],q*q,0.),1))
    w = tl.sqrt(tl.sum(tl.where(other[None,:],q*q,0.),1))
    magnitude = tl.where(small[None,:],u[:,None],tl.where(cars[None,:],v[:,None],w[:,None]))
    group = tl.where(small,2,tl.where(cars,1,0))
    alpha = tl.load(Weights+group)
    beta = tl.load(Weights+4+group)
    shift = magnitude*alpha[None,:]+q*beta[None,:]
    tl.store(Output+src,shift,valid)


@triton.jit
def _apply(Raw,Shift,Output,B:tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0,B)
    k = tl.arange(0,32)
    valid = (i[:,None]<640000)&(k[None,:]<18)
    src = i[:,None]*18+k[None,:]
    pos = (i//6400)*800+((i//32)%100)*8+(i%16)//2
    p = tl.load(Raw+src,valid,-float('inf')).to(tl.float32)
    s = tl.load(Shift+pos[:,None]*17+k[None,:],valid&(k[None,:]<17),0.)
    z = p+s
    x = tl.exp(z-tl.max(z,1)[:,None])
    prob = x/tl.sum(x,1)[:,None]
    tl.store(Output+src,prob,valid)


def check(xyz,p):
    if (xyz.shape!=(6,88,16,44,3) or p.shape!=(4224,88) or not p.is_cuda or
            any(t.device!=p.device or t.dtype!=torch.float32 or not t.is_contiguous() for t in (xyz,p))):
        raise ValueError('Expected contiguous single-capture XYZ and flattened depths')


def visual(xyz,p,v,schedule,ground=None,debug=False):
    check(xyz,p)
    n,a = schedule
    if (n.dtype!=torch.int32 or a.dtype!=torch.float32 or
            any(t.device!=p.device or t.numel()!=4224 or not t.is_contiguous() for t in schedule)
            or (ground is not None and (ground.numel()!=4224 or ground.device!=p.device or
                not ground.is_contiguous() or ground.dtype!=p.dtype))):
        raise ValueError('Expected validated schedule and aligned ground cues')
    length = n.new_zeros(())
    ray = n.new_empty(p.numel())
    col = torch.empty_like(ray)
    mass = p.new_empty(p.numel())
    scale = p.new_empty(2,4224)
    ref = torch.empty_like(p) if debug else mass
    _mix[(4224,)](p,xyz,n,a,ground if ground is not None else a,ray,col,mass,scale,length,ref,
                  ground is not None,debug,num_warps=4)
    total = scale.sum(1)
    grid = old.scatter(v,(ray,col,mass,length),total[0]/total[1].clamp_min(1.e-20))
    return grid,ref if debug else None


def semantic(xyz,p,z,score,weight):
    check(xyz,p)
    if (z.shape!=(4224,17) or weight.shape!=(2,4) or not weight.is_contiguous()
            or any(q.device!=p.device or q.dtype!=p.dtype for q in (z,weight)) or
            (score is not None and (score.device!=p.device or score.shape!=p.shape or score.dtype!=p.dtype))):
        raise ValueError('Incompatible pre-lift prior')
    q = z.softmax(1).contiguous()
    if score is not None:
        classes = torch.arange(17,device=p.device)
        mobile = ((classes>=2)&(classes<=7))|(classes==9)|(classes==10)
        pos = z.masked_fill(~mobile,-torch.inf).softmax(1)
        neg = z.masked_fill(mobile,-torch.inf).softmax(1)
        share = (q*mobile).sum(1).clamp(0.,1.).contiguous()
        contrast = (pos-neg).contiguous()
        score = score.contiguous()
        paired = True
    else:
        score,contrast,share,paired = p,q,q,False
    cell = p.new_zeros((80000,17))
    shift = torch.empty_like(cell)
    _evidence[(4224,)](p,xyz,q,score,contrast,share,cell,paired,num_warps=4)
    _adjust[(triton.cdiv(80000,64),)](cell,weight,shift,64,num_warps=4)
    return shift


def adjust(raw,shift):
    if (not raw.is_cuda or raw.dtype not in (torch.float32,torch.float16) or
            raw.shape!=(200,200,16,18) or shift.shape!=(80000,17) or shift.device!=raw.device
            or shift.dtype!=torch.float32 or not shift.is_contiguous()):
        raise ValueError('Incompatible XYZ logits and class correction')
    output = torch.empty_like(raw,dtype=torch.float16,memory_format=torch.contiguous_format)
    _apply[(triton.cdiv(640000,64),)](raw.contiguous(),shift,output,64,num_warps=4)
    return output
