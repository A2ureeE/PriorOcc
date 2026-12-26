"""Inference-only fused 2D prior + sparse depth pooling for v131/v143 RGB.

Same ray coordinates, original per-view softmax probabilities, rank-two
energy, four height bases, two semantic averages and one elevated max.
No host synchronization on the dynamic number of accepted samples.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _compact(P,TOP,XYZ,XY,Live,Grid,Length,N:tl.constexpr,HW:tl.constexpr,D:tl.constexpr,
             B:tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0,B)
    valid = i<N
    p = tl.load(P+i,valid,0.)
    cam = i//(HW*D)
    pix = cam*HW+i%HW
    peak = tl.load(TOP+pix,valid,-1)
    x = tl.load(XY+i*2,valid,-1)
    y = tl.load(XY+i*2+1,valid,-1)
    z = tl.load(XYZ+i*3+2,valid,-10.)
    keep = valid & ((p>(1./D))|((i//HW)%D==peak)) & (x>=0) & (x<200) & (y>=0) & (y<200) & (z>=-1.) & (z<5.4)
    flag = keep.to(tl.int32)
    idx = tl.cumsum(flag,0)-1
    start = tl.atomic_add(Length,tl.sum(flag,0),sem='relaxed')
    tl.store(Live+start+idx,i,keep)
    tl.store(Grid+start+idx,y*200+x,keep)


@triton.jit
def _normalize(a):
    unnorm = tl.exp(a-tl.max(a,1)[:,None])
    return unnorm/tl.sum(unnorm,1)[:,None]


@triton.jit
def _pool(P,CDF,XYZ,Live,Grid,Length,U,V,S,Gain,X,Ctr,Sig,Image,Rows,
          HW:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    first = tl.program_id(0)*B
    n = tl.load(Length)
    if first<n:
        loc = first + tl.arange(0,B)
        ok = loc<n
        i = tl.load(Live+loc,ok,0)
        dest = tl.load(Grid+loc,ok,0)
        pix = (i//(D*HW))*HW+i%HW
        p = tl.load(P+i,ok,0.)
        z = tl.load(XYZ+3*i+2,ok,0.)
        cdf = tl.load(CDF+i,ok,0.)
        free = tl.minimum(1.,tl.maximum(0.,1.-cdf))
        occ = tl.minimum(1.,tl.maximum(0.,cdf-p))
        f = tl.arange(0,64)
        ctx = tl.load(X+pix[:,None]*64+f[None,:],ok[:,None],0.)
        tl.atomic_add(Image+dest[:,None]*64+f[None,:],p[:,None]*ctx,ok[:,None],sem='relaxed')
        k = tl.arange(0,4)
        a = (z[:,None]-tl.load(Ctr+k)[None,:])/tl.load(Sig+k)[None,:]
        basis = _normalize(-.5*a*a)
        z0 = tl.minimum(1.,tl.maximum(0.,(z+1.)/6.4))
        w = p[:,None]*basis
        address = Rows+72*dest[:,None]+k[None,:]
        tl.atomic_add(address,w,ok[:,None],sem='relaxed')
        tl.atomic_add(address+4,w*z0[:,None],ok[:,None],sem='relaxed')
        tl.atomic_add(address+8,w*(z0*z0)[:,None],ok[:,None],sem='relaxed')
        tl.atomic_add(address+12,basis*free[:,None],ok[:,None],sem='relaxed')
        tl.atomic_add(address+16,basis*occ[:,None],ok[:,None],sem='relaxed')
        ground = tl.sum(tl.where(k[None,:]==0,w,0.),1)
        above = tl.sum(tl.where(k[None,:]>0,w,0.),1)
        peak = tl.max(tl.where(k[None,:]>0,basis,0.),1)*p/(p+.02)
        c = tl.arange(0,32)
        valid = ok[:,None] & (c[None,:]<17)
        u0 = tl.load(U+2*i,ok,0.)
        u1 = tl.load(U+2*i+1,ok,0.)
        gain = tl.load(Gain)
        v0 = tl.load(V+34*pix[:,None]+c[None,:],valid,0.)
        v1 = tl.load(V+34*pix[:,None]+17+c[None,:],valid,0.)
        prior = tl.load(S+17*pix[:,None]+c[None,:],valid,0.)
        score = prior+gain*(u0[:,None]*v0+u1[:,None]*v1)
        q = _normalize(tl.where(c[None,:]<17,score,-float('inf')))
        label = Rows+72*dest[:,None]+20+c[None,:]
        tl.atomic_add(label,ground[:,None]*q,valid,sem='relaxed')
        tl.atomic_add(label+17,above[:,None]*q,valid,sem='relaxed')
        tl.atomic_max(label+34,peak[:,None]*q,valid,sem='relaxed')


def support(points,p):
    n,d,h,w = p.shape
    if (points.shape!=(*p.shape,3) or n!=6 or d!=88 or
        p.dtype!=torch.float32 or points.dtype!=torch.float32 or p.device!=points.device or
        not p.is_cuda or not points.is_contiguous() or not p.is_contiguous()):
        raise ValueError('Expected one aligned, contiguous six-view CUDA frustum')
    top = p.argmax(1).to(torch.int32)
    # Evaluate the same expression as the PyTorch reference. A reciprocal
    # substitution at a pillar boundary can otherwise change an integer ID.
    xy = ((points[...,:2]+40.)/.4).floor().to(torch.int32).contiguous()
    live = torch.empty(p.numel(),dtype=torch.int32,device=p.device)
    grid = torch.empty_like(live)
    length = live.new_zeros(1)
    _compact[(triton.cdiv(p.numel(),256),)](p,top,points,xy,live,grid,length,p.numel(),h*w,d,256)
    return live,grid,length


def unpack(image,rows):
    if rows.shape!=(40000,72) or image.shape!=(40000,64):
        raise ValueError('Wrong pillar buffers')
    weight,wz,wz2,free,occ = rows[:,:20].reshape(40000,5,4).unbind(1)
    den = weight+.05
    mean = wz/den
    std = weight/den*((wz2/den-mean.square()).clamp_min(0.)+1.e-6).sqrt()
    moments = torch.stack((weight/(weight.sum(1,keepdim=True)+.05),mean,std,
                           torch.log1p(free*2.),torch.log1p(occ*2.)),-1).flatten(1)
    low = rows[:,20:37]/den[:,:1]
    high = rows[:,37:54]/(weight[:,1:].sum(1,keepdim=True)+.05)
    state = torch.cat((moments,low,high,rows[:,54:71]),1)
    return (image.view(1,200,200,64).permute(0,3,1,2),
            state.view(1,200,200,71).permute(0,3,1,2).contiguous())


def fused(points,p,context,semantic,u,v,vbasis,gain):
    if torch.is_grad_enabled():
        raise ValueError('Inference only')
    n,d,h,w = p.shape
    if (semantic.shape!=(n,17,h,w) or context.shape!=(n,64,h,w)
        or u.shape!=(p.numel(),2) or v.shape!=(n*h*w,2,17)
        or vbasis.k_layers!=4 or gain.numel()!=1 or any(
            x.device!=p.device or x.dtype!=torch.float32
            for x in (semantic,context,u,v,gain,vbasis.ctrs,vbasis.log_sigs))):
        raise ValueError('Incompatible joint evidence')
    p = p.contiguous()
    points = points.contiguous()
    with torch.cuda.device(p.device):
        live,grid,length = support(points,p)
        image = p.new_zeros(40000,64)
        rows = p.new_zeros(40000,72)
        _pool[(triton.cdiv(p.numel(),16),)](
            p,p.cumsum(1),points,live,grid,length,u.contiguous(),v.contiguous(),
            semantic.permute(0,2,3,1).contiguous(),gain,context.permute(0,2,3,1).contiguous(),
            vbasis.ctrs,vbasis.sigs(),image,rows,h*w,d,16,num_warps=4)
    return unpack(image,rows)


class FusedSpatial:
    """Replacement for the tested single-scene stream only, no training patch."""
    requires_prior = False
    student = True

    def __init__(self,spatial):
        if (spatial.training or spatial.variant not in ('Real_v96_both','Real_v109_both')
                or spatial.height_mode!='layers' or not spatial.student or spatial.requires_prior
                or getattr(spatial,'live_transform',None) is not None):
            raise ValueError('Unmodified evaluation student required')
        self.base = spatial
        self.variant = spatial.variant

    def forward_frame(self,feat,prior,points,state=None,pose=None):
        net = self.base
        if (torch.is_grad_enabled() or net.training or any(t is not None for t in (prior,state,pose))):
            raise ValueError('Only a single self-contained camera evaluation is supported')
        raw = net.depth_conv(feat.float())
        depth,context = raw[:,:88],raw[:,88:]
        p,sv,_,u,v = net.lifter.forward_marginal(depth,context)
        visual,compact = fused(points,p,context,sv,u,v,net.vbasis,net.lifter.j_scale)
        return net.net(visual,compact,hist_compact=None,return_aux=False),p,None,None
