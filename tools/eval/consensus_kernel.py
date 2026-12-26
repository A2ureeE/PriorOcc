"""One-pass voting on two decision records from the *same* spatial student.

Loads and normalizes each source posterior once. In both modes a label
already chosen by the independent decision is retained unconditionally.
"""
import torch
import triton
import triton.language as tl
import numpy as np

from tools.eval.path_kernel import _read
from tools.eval.transport_kernel import index_maps
from tools.eval.ego_motion import unpack


@triton.jit
def _occupied(a,b,u,d,ref,c):
    world = a*tl.load(ref)+b*tl.load(ref+1)
    local = u*tl.load(ref+2)+d*tl.load(ref+3)
    joint = (world+local)*tl.load(ref+40+c,c<18,0.)[None,:]
    top = tl.max(tl.where(c[None,:]<17,joint,-1.),1)
    vacancy = tl.sum(tl.where(c[None,:]==17,joint,0.),1)
    return top>=vacancy


@triton.jit
def _semantic(a,b,u,d,offset,c,valid_pair,FIRST:tl.constexpr):
    world = a*tl.load(offset)+b*tl.load(offset+1)
    local = u*tl.load(offset+2)+d*tl.load(offset+3)
    if not FIRST:
        g = tl.load(offset+4+c,c<18,0.)
        h = tl.load(offset+22+c,c<18,0.)
        s = tl.load(offset+58+c,c<18,0.)
        t = tl.load(offset+76+c,c<18,0.)
        change = tl.where(valid_pair[:,None],a-b,0.)
        world *= tl.exp(g[None,:]*tl.abs(change)+s[None,:]*change)
        local *= tl.exp(h[None,:]*tl.abs(u-d)+t[None,:]*(u-d))
    scores = (world+local)*tl.load(offset+40+c,c<18,0.)[None,:]
    return tl.argmax(tl.where(c[None,:]<17,scores,-1.),1)


@triton.jit
def _vote(old,now,maps,coeffs,out,N:tl.constexpr,Z:tl.constexpr,
          BLOCK:tl.constexpr,FIRST:tl.constexpr,AGREE:tl.constexpr,SKIP:tl.constexpr):
    k = tl.program_id(1)
    v = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    c = tl.arange(0,32)
    valid = (v[:,None]<N)&(c[None,:]<18)
    site = maps+v//Z+3*k*(N//Z)
    i = tl.load(site,v<N,-1)*Z+v%Z
    j = tl.load(site+N//Z,v<N,-1)*Z+v%Z
    a = _read(now,i,c,valid)
    u = _read(now,v,c,valid)
    if FIRST:
        b = tl.full((BLOCK,32),0.,tl.float32)
        d = tl.full((BLOCK,32),0.,tl.float32)
    else:
        b = _read(old,j,c,valid)
        d = _read(old,v,c,valid)
    row = coeffs+94*k
    original = _occupied(a,b,u,d,row,c)
    extra = _occupied(a,b,u,d,row+2*470,c)
    candidate = (v<N)&(original==0)&extra
    pair = (i>=0)&(j>=0)
    answer = _semantic(a,b,u,d,row+470,c,pair,FIRST)
    if AGREE:
        if SKIP:
            if tl.sum(candidate.to(tl.int32),0)>0:
                alt = _semantic(a,b,u,d,row+3*470,c,pair,FIRST)
                candidate = candidate & (answer==alt)
        else:
            alt = _semantic(a,b,u,d,row+3*470,c,pair,FIRST)
            candidate = candidate & (answer==alt)
    label = tl.where(original|candidate,answer,17)
    tl.store(out+k*N+v,label,v<N)


def combine(independent,coupled):
    tables = []
    for cfg in (independent,coupled):
        if len(cfg)!=3 or cfg[1]!=2 or cfg[2] is None:
            raise ValueError('Expected semantic flux and dual vacancy paths')
        tables.extend([cfg[2],cfg[0]])
    if any(t.shape!=(5,94) or t.dtype!=torch.float32 or t.device!=tables[0].device
           for t in tables):
        raise ValueError('Incompatible path table')
    return torch.stack(tables).contiguous()


def predict(obs,delta,table,*,first=False,policy='agree'):
    if len(obs)!=2 or policy not in ('union','agree','skip'):
        raise ValueError('Need a posterior pair and a known vote')
    previous,now = obs
    nx,ny,nz,c = now.shape
    if (c!=18 or not now.is_cuda or any(x.shape!=now.shape or x.device!=now.device or
            x.dtype!=torch.float16 or not x.is_contiguous() for x in obs)):
        raise ValueError('Expected two CUDA XYZ18 posteriors')
    if (table.device!=now.device or table.shape!=(4,5,94) or not table.is_contiguous()
            or table.dtype!=torch.float32):
        raise ValueError('Malformed vote parameters')
    with torch.cuda.device(now.device):
        delta,forecast = unpack(delta)
        maps = index_maps([np.eye(4),delta],nx,ny,now.device,forecast)
        labels = torch.empty((5,nx,ny,nz),dtype=torch.uint8,device=now.device)
        n = nx*ny*nz
        _vote[(triton.cdiv(n,64),5)](previous,now,maps,table,labels,n,nz,64,first,
                                   policy!='union',policy=='skip')
        return labels
