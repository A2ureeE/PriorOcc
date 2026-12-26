"""Fused joint XYZ semantic label readout for two adjacent nonrecursive posteriors."""
import numpy as np
import torch
import triton
import triton.language as tl

from tools.eval.transport_kernel import index_maps


@triton.jit
def _read(probs, idx, c, valid):
    values = tl.load(probs+idx[:,None]*18+c[None,:],valid & (idx[:,None]>=0),0.).to(tl.float32)
    return values/tl.maximum(tl.sum(values,1),1e-8)[:,None]


@triton.jit
def _paths(old,now,maps,coeffs,labels,N:tl.constexpr,Z:tl.constexpr,
           BLOCK:tl.constexpr,CONTRAST:tl.constexpr,FIRST:tl.constexpr):
    k = tl.program_id(1)
    v = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    c = tl.arange(0,32)
    valid = (v[:,None]<N) & (c[None,:]<18)
    site = maps+v//Z
    # The first two maps are delta^k and delta^(k+1).
    i = tl.load(site+3*k*(N//Z),v<N,-1)*Z+v%Z
    j = tl.load(site+(3*k+1)*(N//Z),v<N,-1)*Z+v%Z
    a = _read(now,i,c,valid)
    u = _read(now,v,c,valid)
    offset = coeffs+58*k
    world = a*tl.load(offset)
    local = u*tl.load(offset+2)
    if not FIRST:
        b = _read(old,j,c,valid)
        d = _read(old,v,c,valid)
        world += b*tl.load(offset+1)
        local += d*tl.load(offset+3)
        if CONTRAST:
            f_idx = tl.load(site+N//Z,v<N,-1)*Z+v%Z
            e = _read(old,i,c,valid)
            f = _read(old,f_idx,c,valid)
            g = tl.load(offset+4+c,c<18,0.)
            h = tl.load(offset+22+c,c<18,0.)
            world *= tl.exp(tl.where(((i>=0)&(j>=0))[:,None],g[None,:]*(b-e),0.))
            local *= tl.exp(tl.where((f_idx>=0)[:,None],h[None,:]*(d-f),0.))
    bias = tl.load(offset+40+c,c<18,0.)
    scores = (world+local)*bias[None,:]
    cls = tl.argmax(tl.where(valid,scores,-1.),1)
    tl.store(labels+k*N+v,cls,v<N)


@torch.no_grad()
def prepare(head):
    w = head.routes.softmax(1)
    if w.shape[1]==3:
        w = torch.nn.functional.pad(w,(0,1))
    s = head.agreement.index_select(-1,head.groups).flatten(1)
    table = torch.cat((w,s,head.bias.exp()[None,:].expand(5,-1)),1)
    if table.shape!=(5,58) or not torch.isfinite(table).all():
        raise ValueError('Invalid path coefficients')
    return table.contiguous(), head.mode=='contrast'


def predict(obs,delta,config,first=False):
    previous,now = obs
    params,contrast = config
    nx,ny,nz,c = now.shape
    if not now.is_cuda or c!=18 or any(x.shape!=now.shape or x.device!=now.device or
            x.dtype!=torch.float16 or not x.is_contiguous() for x in obs):
        raise ValueError('Expected contiguous CUDA FP16 probabilities in XYZC order')
    if (params.dtype!=torch.float32 or params.shape!=(5,58) or params.device!=now.device
            or not params.is_contiguous()):
        raise ValueError('Invalid prepared parameters')
    n = nx*ny*nz
    with torch.cuda.device(now.device):
        maps = index_maps([np.eye(4),delta],nx,ny,now.device)
        labels = torch.empty((5,nx,ny,nz),dtype=torch.uint8,device=now.device)
        _paths[(triton.cdiv(n,64),5)](previous,now,maps,params,labels,n,nz,64,contrast,first)
        return labels
