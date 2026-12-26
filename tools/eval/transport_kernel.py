"""Optional CUDA fast path for the 20- and 80-scalar transport heads.

Input probabilities are FP16, XYZC contiguous, ordered oldest to newest.
The fused inference kernel produces all five label volumes directly. It does
not interpolate probabilities, read labels or allocate a 5 x 4 x XYZC buffer.
"""
import numpy as np
import torch
import triton
import triton.language as tl

from tools.eval.forecast_priorocc_mini import planar, STEP


@triton.jit
def _maps(transforms, out, NX: tl.constexpr, NY: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    m = transforms + h*6
    x = (i // NY).to(tl.float64) + 0.5 - NX*0.5
    y = (i % NY).to(tl.float64) + 0.5 - NY*0.5
    a = tl.floor(tl.load(m)*x + tl.load(m+1)*y + tl.load(m+2) + NX*0.5).to(tl.int32)
    b = tl.floor(tl.load(m+3)*x + tl.load(m+4)*y + tl.load(m+5) + NY*0.5).to(tl.int32)
    inside = (a >= 0) & (a < NX) & (b >= 0) & (b < NY)
    tl.store(out+h*(NX*NY)+i, tl.where(inside,a*NY+b,-1),mask=i<NX*NY)


@triton.jit
def _vote(now, last, old, maps, lookup, risk, out, N: tl.constexpr, Z: tl.constexpr,
          PRESENT: tl.constexpr, BLOCK: tl.constexpr, ADJUST: tl.constexpr):
    v = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    k = tl.program_id(1)
    c = tl.arange(0,32)
    p = maps + 3*k*(N//Z) + v//Z
    i = tl.load(p, v<N, -1)
    j = tl.load(p+N//Z, v<N, -1)
    l = tl.load(p+2*(N//Z), v<N, -1)
    support = ((i>=0).to(tl.int32) + 2*(j>=0).to(tl.int32) + 4*(l>=0).to(tl.int32)) & PRESENT
    table = lookup + (8*k+support[:,None])*72 + c[None,:]
    valid = (v[:,None] < N) & (c[None,:] < 18)
    d = (v%Z)[:,None]*18 + c[None,:]
    a = tl.load(now+i[:,None]*(Z*18)+d, valid & (i[:,None]>=0), 0.).to(tl.float32)
    b = tl.load(last+j[:,None]*(Z*18)+d, valid & (j[:,None]>=0), 0.).to(tl.float32)
    e = tl.load(old+l[:,None]*(Z*18)+d, valid & (l[:,None]>=0), 0.).to(tl.float32)
    f = tl.load(now+v[:,None]*18+c[None,:], valid, 0.).to(tl.float32)
    wa = tl.load(table,valid,0.)
    wb = tl.load(table+18,valid,0.)
    we = tl.load(table+36,valid,0.)
    wf = tl.load(table+54,valid,0.)
    if ADJUST:
        a = a / tl.maximum(tl.sum(a,1),1e-8)[:,None]
        b = b / tl.maximum(tl.sum(b,1),1e-8)[:,None]
        e = e / tl.maximum(tl.sum(e,1),1e-8)[:,None]
        f = f / tl.maximum(tl.sum(f,1),1e-8)[:,None]
    score = a*wa + b*wb + e*we + f*wf
    if ADJUST:
        var = wa*(a-score)*(a-score) + wb*(b-score)*(b-score)
        var += we*(e-score)*(e-score) + wf*(f-score)*(f-score)
        disagreement = tl.minimum(1.,var/tl.maximum(score*(1.-score),1e-8))
        bias = tl.load(risk+c,c<18,0.)
        coef = tl.load(risk+c+18,c<18,0.)
        score = score*tl.exp(bias[None,:] + coef[None,:]*disagreement)
    label = tl.argmax(tl.where(valid,score,-1.),1)
    tl.store(out+k*N+v,label, v<N)


@torch.no_grad()
def prepare(head):
    """Precompute all 8 availability patterns per horizon and class."""
    if hasattr(head, 'risk'):
        w = head.weights[:,:,None].expand(-1,-1,18)
    else:
        if head.method not in ('blind', 'semantic'):
            raise ValueError('Expected either shared or semantic routes')
        w = head.routes.softmax(1).index_select(-1,head.groups)
    avail = w.new_tensor([[(s>>b)&1 for b in range(3)]+[1] for s in range(8)])
    w = w[:,None] * avail[None,:,:,None]
    return (w/w.sum(2, keepdim=True).clamp_min(1e-10)).contiguous()


def index_maps(poses, nx, ny, device, forecast=None):
    prev, delta = map(planar,poses)
    p = (np.stack([np.linalg.matrix_power(delta,k) for k in range(5)])
         if forecast is None else forecast)
    source = np.stack([np.eye(3),delta,delta@prev])
    inv = np.linalg.inv(p[:,None] @ source[None])[:,:,:2,:].copy()
    inv[...,2] /= STEP
    m = torch.as_tensor(inv,device=device)
    idx = torch.empty((5,3,nx*ny),dtype=torch.int32,device=device)
    _maps[(triton.cdiv(nx*ny,256),15)](m,idx,nx,ny,256)
    return idx


def predict(frames, poses, lookup, length=3, risk=None):
    if len(frames)!=3 or length not in (1,2,3):
        raise ValueError('Pad absent frames on the left and pass the available length')
    old,last,now = frames
    nx,ny,nz,c = now.shape
    if not now.is_cuda or c!=18 or any(x.shape!=now.shape or x.device!=now.device or
            x.dtype!=torch.float16 or not x.is_contiguous() for x in frames):
        raise ValueError('Need contiguous CUDA FP16 XYZ18 probabilities')
    if (lookup.shape != (5,8,4,18) or lookup.device!=now.device or
            lookup.dtype!=torch.float32 or not lookup.is_contiguous()):
        raise ValueError('Invalid weight table')
    if risk is not None and (risk.shape != (2,18) or risk.device!=now.device or
            risk.dtype!=torch.float32 or not risk.is_contiguous()):
        raise ValueError('Invalid risk coefficients')
    with torch.cuda.device(now.device):
        idx = index_maps(poses,nx,ny,now.device)
        out = torch.empty((5,nx,ny,nz),dtype=torch.uint8,device=now.device)
        n = nx*ny*nz
        _vote[(triton.cdiv(n,64),5)](now,last,old,idx,lookup,risk,out,n,nz,(1<<length)-1,64,risk is not None)
        return out
