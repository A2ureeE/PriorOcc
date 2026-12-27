"""Warp the last two world observations together. Local paths stay intact."""
import numpy as np
import torch
import triton
import triton.language as tl
from tools.eval.path_kernel import _read, index_maps, unpack


@triton.jit
def _moving(old,now,maps,coeffs,base,lookup,field,prior_lookup,prior_field,labels,N:tl.constexpr,Z:tl.constexpr,B:tl.constexpr):
    k = tl.program_id(1)
    v = tl.program_id(0)*B + tl.arange(0,B)
    c = tl.arange(0,32)
    valid = (v[:,None]<N)&(c[None,:]<18)
    site = maps+v//Z
    i = tl.load(site+3*k*(N//Z),v<N,-1)*Z+v%Z
    j = tl.load(site+(3*k+1)*(N//Z),v<N,-1)*Z+v%Z
    a = _read(now,i,c,valid)
    if k>0:
        row = tl.load(lookup+(k-1)*(N//Z)+i//Z,(i>=0)&(v<N),-1)
        changed = _read(field,row*Z+v%Z,c,valid)
        a = tl.where((row>=0)[:,None],changed,a)
    u = _read(now,v,c,valid)
    b = _read(old,j,c,valid)
    index = tl.load(prior_lookup+k*(N//Z)+j//Z,(j>=0)&(v<N),-1)
    aligned = _read(prior_field,index*Z+v%Z,c,valid)
    b = tl.where((index>=0)[:,None],aligned,b)
    d = _read(old,v,c,valid)
    p,r = coeffs+94*k,base+94*k
    world = a*tl.load(p)+b*tl.load(p+1)
    local = u*tl.load(p+2)+d*tl.load(p+3)
    ref_world = a*tl.load(r)+b*tl.load(r+1)
    ref_local = u*tl.load(r+2)+d*tl.load(r+3)
    g = tl.load(p+4+c,c<18,0.)
    h = tl.load(p+22+c,c<18,0.)
    s = tl.load(p+58+c,c<18,0.)
    t = tl.load(p+76+c,c<18,0.)
    change = tl.where(((i>=0)&(j>=0))[:,None],a-b,0.)
    world *= tl.exp(g[None,:]*tl.abs(change)+s[None,:]*change)
    local *= tl.exp(h[None,:]*tl.abs(u-d)+t[None,:]*(u-d))
    scores = (world+local)*tl.load(p+40+c,c<18,0.)[None,:]
    joint = (ref_world+ref_local)*tl.load(r+40+c,c<18,0.)[None,:]
    free = tl.argmax(tl.where(valid,joint,-1.),1)==17
    label = tl.argmax(tl.where(valid&(c[None,:]<17),scores,-1.),1)
    tl.store(labels+k*N+v,tl.where(free,17,label),v<N)


def trajectory(pose,nx,ny,device):
    delta,forecast = unpack(pose)
    return index_maps([np.eye(4),delta],nx,ny,device,forecast)


def predict(previous,now,maps,head,update,history):
    coeff,mode,base = head
    nx,ny,nz,c = now.shape
    if (mode!=2 or base is None or c!=18 or previous.shape!=now.shape
            or maps.shape!=(5,3,nx*ny) or maps.dtype!=torch.int32 or not now.is_cuda
            or coeff.shape!=(5,94) or base.shape!=(5,94) or coeff.dtype!=torch.float32
            or base.dtype!=torch.float32 or update.lookup.dtype!=torch.int32
            or update.lookup.shape!=(4,nx*ny) or update.field.shape[1:]!=(nz,18)
            or history.lookup.shape!=(5,nx*ny) or history.field.shape[1:]!=(nz,18)
            or history.lookup.dtype!=torch.int32
            or any(p.dtype!=torch.float16 for p in (previous,now,update.field,history.field))
            or any(x.device!=now.device or not x.is_contiguous()
                   for x in (previous,now,maps,coeff,base,update.field,update.lookup,
                             history.field,history.lookup))):
        raise ValueError('Incompatible sparse world routes')
    field = update.field if len(update.field) else now
    prior_field = history.field if len(history.field) else previous
    n = nx*ny*nz
    out = torch.empty((5,nx,ny,nz),dtype=torch.uint8,device=now.device)
    _moving[(triton.cdiv(n,64),5)](previous,now,maps,coeff,base,update.lookup,field,
                                   history.lookup,prior_field,out,n,nz,64)
    return out
