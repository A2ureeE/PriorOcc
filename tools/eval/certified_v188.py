"""GPU short circuit for fixed_flux. A certificate or the complete original decision.

The label and current probability are per-voxel, never a column-wide static
flag. All fallbacks operate on the original, normalized FP16 posteriors.
"""
import numpy as np
import torch
import triton
import triton.language as tl

from tools.eval import path_kernel as full


@triton.jit
def _describe(X,G,S,Lam,Output,N:tl.constexpr,JOINT:tl.constexpr,B:tl.constexpr):
    v = tl.program_id(0)*B+tl.arange(0,B)
    c = tl.arange(0,32)
    valid = (v[:,None]<N)&(c[None,:]<18)
    p = full._read(X,v,c,valid)
    gate = p*tl.load(G+40+c,c<18,0.)[None,:]
    free = tl.sum(tl.where(c[None,:]==17,gate,0.),1)
    if JOINT:
        best,top = tl.max(tl.where(c[None,:]<17,gate,-1.),1,return_indices=True)
        win = tl.sum(tl.where(c[None,:]==top[:,None],p,0.),1)
        bound = p*tl.load(S+40+c,c<17,0.)[None,:]*tl.exp(
            p*tl.load(Lam+c,c<17,0.)[None,:])
        rival = tl.max(tl.where(c[None,:]==top[:,None],0.,bound),1)
        tl.store(Output+4*v,free-best,v<N)
        tl.store(Output+4*v+1,top.to(tl.float32),v<N)
        tl.store(Output+4*v+2,win,v<N)
        tl.store(Output+4*v+3,rival,v<N)
    else:
        best = tl.max(tl.where(c[None,:]<17,gate,-1.),1)
        tl.store(Output+v,free-best,v<N)


@triton.jit
def _lohi(Features,Id,Mask,Label,Gate,Sem,Lam,gb,sb):
    t = tl.load(Features+4*Id+1,Mask,0.).to(tl.int32)
    p = tl.load(Features+4*Id+2,Mask,0.)
    cap = tl.load(Features+4*Id+3,Mask,0.)
    match = t==Label
    own = p*tl.load(Gate+40+t)
    lower = tl.where(match,p,0.)
    upper = tl.where(match,p,tl.minimum(1.,tl.minimum(own/gb,cap/sb)))
    excess = tl.where(match,0.,own)
    # A different winner also competes with Label and is absent from cap.
    other = p*tl.load(Sem+40+t)*tl.exp(p*tl.load(Lam+t))
    rival = tl.where(match,cap,tl.maximum(cap,other))
    return lower,upper,excess,rival


@triton.jit
def _floor(LoA,HiA,LoB,HiB,G,S,Active):
    left = LoA-HiB
    right = HiA-LoB
    value = tl.minimum(G*tl.abs(left)+S*left,G*tl.abs(right)+S*right)
    value = tl.where((left<=0.)&(right>=0.),tl.minimum(value,0.),value)
    # (1 + x/4)_+^4 is an inexpensive lower bound on exp(x).
    h = tl.maximum(1.+tl.where(Active,value,0.)*.25,0.)
    return (h*h)*(h*h)


@triton.jit
def _screen(Past,Now,Maps,S,G,Lam,Labels,Work,Counts,N:tl.constexpr,Z:tl.constexpr,
            JOINT:tl.constexpr,B:tl.constexpr):
    v = tl.program_id(0)*B+tl.arange(0,B)
    k = tl.program_id(1)
    valid = v<N
    site = Maps+v//Z+3*k*(N//Z)
    i = tl.load(site,valid,-1)*Z+v%Z
    j = tl.load(site+N//Z,valid,-1)*Z+v%Z
    has_a,has_b = valid&(i>=0),valid&(j>=0)
    g,s = G+94*k,S+94*k
    ga,gb,gu,gd = tl.load(g),tl.load(g+1),tl.load(g+2),tl.load(g+3)
    if JOINT:
        da = tl.load(Now+4*i,has_a,0.)
        db = tl.load(Past+4*j,has_b,0.)
        du = tl.load(Now+4*v,valid,0.)
        dd = tl.load(Past+4*v,valid,0.)
    else:
        da = tl.load(Now+i,has_a,0.)
        db = tl.load(Past+j,has_b,0.)
        du = tl.load(Now+v,valid,0.)
        dd = tl.load(Past+v,valid,0.)
    gap = (ga*da+gb*db)+(gu*du+gd*dd)
    free = gap>2.e-5
    if JOINT:
        label = tl.load(Now+4*i+1,has_a,0.).to(tl.int32)
        scale_g = tl.load(g+40+label)
        scale_s = tl.load(s+40+label)
        al = tl.load(Now+4*i+2,has_a,0.)
        ar = tl.load(Now+4*i+3,has_a,0.)
        bl,bh,bo,br = _lohi(Past,j,has_b,label,g,s,Lam,scale_g,scale_s)
        ul,uh,uo,ur = _lohi(Now,v,valid,label,g,s,Lam,scale_g,scale_s)
        dl,dh,do,dr = _lohi(Past,v,valid,label,g,s,Lam,scale_g,scale_s)
        occupied = (gap+gb*bo+gu*uo+gd*do)<-2.e-5
        wa,wb,wu,wd = tl.load(s),tl.load(s+1),tl.load(s+2),tl.load(s+3)
        lower_a = _floor(al,al,bl,bh,tl.load(s+4+label),tl.load(s+58+label),has_a&has_b)
        lower_u = _floor(ul,uh,dl,dh,tl.load(s+22+label),tl.load(s+76+label),valid)
        lower = scale_s*((wa*al+wb*bl)*lower_a+(wu*ul+wd*dl)*lower_u)
        upper = (wa*ar+wb*br)+(wu*ur+wd*dr)
        hit = has_a&occupied&(lower>upper*1.0001+2.e-5)
        resolved = free|hit
        guess = tl.where(hit,label,17)
    else:
        resolved = free
        guess = tl.full((B,),17,tl.int32)
    tl.store(Labels+k*N+v,guess,valid)
    pending = valid&(resolved==0)
    flags = pending.to(tl.int32)
    length = tl.sum(flags,0)
    if length>0:
        index = tl.cumsum(flags,0)-1
        start = tl.atomic_add(Counts+k,length,sem='relaxed')
        tl.store(Work+k*N+start+index,v,pending)


@triton.jit
def _complete(Old,Now,Maps,S,G,Labels,Work,Counts,N:tl.constexpr,Z:tl.constexpr,B:tl.constexpr):
    first = tl.program_id(0)*B
    k = tl.program_id(1)
    length = tl.load(Counts+k)
    if first<length:
        index = first+tl.arange(0,B)
        ok = index<length
        v = tl.load(Work+k*N+index,ok,0)
        c = tl.arange(0,32)
        valid = ok[:,None]&(c[None,:]<18)
        site = Maps+v//Z
        i = tl.load(site+3*k*(N//Z),ok,-1)*Z+v%Z
        j = tl.load(site+(3*k+1)*(N//Z),ok,-1)*Z+v%Z
        a = full._read(Now,i,c,valid)
        u = full._read(Now,v,c,valid)
        offset = S+94*k
        world = a*tl.load(offset)
        local = u*tl.load(offset+2)
        ref = G+94*k
        ref_world = a*tl.load(ref)
        ref_local = u*tl.load(ref+2)
        b = full._read(Old,j,c,valid)
        d = full._read(Old,v,c,valid)
        world += b*tl.load(offset+1)
        local += d*tl.load(offset+3)
        ref_world += b*tl.load(ref+1)
        ref_local += d*tl.load(ref+3)
        g = tl.load(offset+4+c,c<18,0.)
        h = tl.load(offset+22+c,c<18,0.)
        s = tl.load(offset+58+c,c<18,0.)
        t = tl.load(offset+76+c,c<18,0.)
        change = tl.where(((i>=0)&(j>=0))[:,None],a-b,0.)
        world *= tl.exp(g[None,:]*tl.abs(change)+s[None,:]*change)
        local *= tl.exp(h[None,:]*tl.abs(u-d)+t[None,:]*(u-d))
        bias = tl.load(offset+40+c,c<18,0.)
        scores = (world+local)*bias[None,:]
        joint = (ref_world+ref_local)*tl.load(ref+40+c,c<18,0.)[None,:]
        free = tl.argmax(tl.where(valid,joint,-1.),1)==17
        cls = tl.argmax(tl.where(valid&(c[None,:]<17),scores,-1.),1)
        tl.store(Labels+k*N+v,tl.where(free,17,cls),ok)


def prepare(config):
    """Precompute the classwise Jensen coefficient over all times and both pairs."""
    s,mode,g = config
    if (mode!=2 or g is None or s.shape!=(5,94) or g.shape!=s.shape
            or s.dtype!=torch.float32 or g.dtype!=s.dtype or s.device!=g.device
            or not s.is_contiguous() or not g.is_contiguous() or
            not torch.isfinite(s).all() or not torch.isfinite(g).all()):
        raise ValueError('Expected the two calibrated fixed_flux tables')
    if ((s[:,40:58]<=0).any() or (g[:,40:58]<=0).any() or
            (s[:,:4]<=0).any() or (g[:,:4]<=0).any() or
            not torch.equal(s[:,40:58],s[0:1,40:58].expand(5,-1)) or
            not torch.equal(g[:,40:58],g[0:1,40:58].expand(5,-1))):
        raise ValueError('All horizons must share positive class factors')
    w,v = s[:,:4].double().view(5,2,2).unbind(-1)
    rho = (w+v)/(2*(w*v).sqrt())
    mag = s[:,4:40].double().view(5,2,18)
    sign = s[:,58:].double().view(5,2,18)
    lam = (rho[...,None]*(mag+sign.abs()).clamp_min(0)).amax((0,1))[:17].float().contiguous()
    if (mag.abs().max()>32 or sign.abs().max()>32 or
            any((p[:,:4].sum(1)-1).abs().max()>1.e-5 for p in (s,g))):
        raise ValueError('Expected normalized positive mixtures and moderate flux')
    if not torch.isfinite(lam).all() or lam.max()>60 or max(
            float(s[:,40:58].max()),float(g[:,40:58].max()))>64:
        raise ValueError('Use the full readout for extreme parameters')
    return s,g,lam


def validate(x):
    if (not x.is_cuda or not x.is_contiguous() or x.dtype!=torch.float16 or x.ndim!=4 or
            x.shape[-1]!=18 or min(x.shape[:3])<=0):
        raise ValueError('Expected contiguous CUDA half XYZ posteriors')


@torch.no_grad()
def describe(posterior,params,joint):
    validate(posterior)
    s,g,lam = params
    if any(y.device!=posterior.device for y in params):
        raise ValueError('Mismatched readout device')
    n = posterior.numel()//18
    data = torch.empty((n,4 if joint else 1),device=posterior.device,dtype=torch.float32)
    with torch.cuda.device(posterior.device):
        _describe[(triton.cdiv(n,64),)](posterior,g,s,lam,data,n,joint,64)
    return data


@torch.no_grad()
def predict(pair,delta,params,features,joint,*,debug=False):
    """Hot frames only. Cold starts continue through path_kernel.predict."""
    old,now = pair
    validate(old)
    validate(now)
    s,g,lam = params
    nx,ny,nz,_ = now.shape
    n = nx*ny*nz
    if (old.shape!=now.shape or len(features)!=2 or any(x.device!=now.device for x in
            (*features,old,*params)) or any(x.dtype!=torch.float32 or not x.is_contiguous()
            or x.shape!=(n,4 if joint else 1) for x in features)):
        raise ValueError('Expected aligned source descriptors')
    with torch.cuda.device(now.device):
        motion,forecast = full.unpack(delta)
        maps = full.index_maps([np.eye(4),motion],nx,ny,now.device,forecast)
        labels = torch.empty((5,nx,ny,nz),device=now.device,dtype=torch.uint8)
        work = torch.empty((5,n),device=now.device,dtype=torch.int32)
        counts = torch.zeros(5,device=now.device,dtype=torch.int32)
        _screen[(triton.cdiv(n,128),5)](*features,maps,s,g,lam,labels,work,counts,n,nz,joint,128)
        if debug:
            before = labels.clone()
        _complete[(triton.cdiv(n,64),5)](old,now,maps,s,g,labels,work,counts,n,nz,64)
        if debug:
            return labels,counts,work,before
        return labels
