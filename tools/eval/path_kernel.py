"""Fused joint XYZ semantic label readout for two adjacent nonrecursive posteriors."""
import numpy as np
import torch
import triton
import triton.language as tl

from tools.eval.transport_kernel import index_maps
from tools.eval.ego_motion import unpack


@triton.jit
def _read(probs, idx, c, valid):
    values = tl.load(probs+idx[:,None]*18+c[None,:],valid & (idx[:,None]>=0),0.).to(tl.float32)
    return values/tl.maximum(tl.sum(values,1),1e-8)[:,None]


@triton.jit
def _release(free,old,rate,c):
    f = c[None,:]==17
    vacancy = tl.maximum(free-tl.sum(tl.where(f,old,0.),1),0.)
    loss = tl.where(f,0.,old*rate[None,:]*vacancy[:,None])
    return old+tl.where(f,tl.sum(loss,1)[:,None],-loss)


@triton.jit
def _paths(old,now,maps,coeffs,base,visibility,update,labels,N:tl.constexpr,Z:tl.constexpr,
           BLOCK:tl.constexpr,MODE:tl.constexpr,FIRST:tl.constexpr,FIXED:tl.constexpr):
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
    offset = coeffs+94*k
    world = a*tl.load(offset)
    local = u*tl.load(offset+2)
    if FIXED and MODE!=7:
        ref = base+94*k
        ref_world = a*tl.load(ref)
        ref_local = u*tl.load(ref+2)
    if not FIRST and MODE!=4:
        b = _read(old,j,c,valid)
        d = _read(old,v,c,valid)
        if MODE==3 or (MODE==5 or MODE==6):
            if MODE==3:
                af = tl.sum(tl.where(c[None,:]==17,a,0.),1)
                uf = tl.sum(tl.where(c[None,:]==17,u,0.),1)
            else:
                af = tl.load(visibility+2*i+(MODE-5),(i>=0)&(v<N),0.)
                uf = tl.load(visibility+2*v+(MODE-5),v<N,0.)
            b = _release(af,b,tl.load(offset+4+c,c<18,0.),c)
            d = _release(uf,d,tl.load(offset+22+c,c<18,0.),c)
        world += b*tl.load(offset+1)
        local += d*tl.load(offset+3)
        if FIXED and MODE!=7:
            ref_world += b*tl.load(ref+1)
            ref_local += d*tl.load(ref+3)
        if MODE==1:
            f_idx = tl.load(site+N//Z,v<N,-1)*Z+v%Z
            e = _read(old,i,c,valid)
            f = _read(old,f_idx,c,valid)
            g = tl.load(offset+4+c,c<18,0.)
            h = tl.load(offset+22+c,c<18,0.)
            world *= tl.exp(tl.where(((i>=0)&(j>=0))[:,None],g[None,:]*(b-e),0.))
            local *= tl.exp(tl.where((f_idx>=0)[:,None],h[None,:]*(d-f),0.))
        elif MODE==2:
            g = tl.load(offset+4+c,c<18,0.)
            h = tl.load(offset+22+c,c<18,0.)
            s = tl.load(offset+58+c,c<18,0.)
            t = tl.load(offset+76+c,c<18,0.)
            change = tl.where(((i>=0)&(j>=0))[:,None],a-b,0.)
            world *= tl.exp(g[None,:]*tl.abs(change)+s[None,:]*change)
            local *= tl.exp(h[None,:]*tl.abs(u-d)+t[None,:]*(u-d))
    bias = tl.load(offset+40+c,c<18,0.)
    scores = (world+local)*bias[None,:]
    if MODE==7:
        # The free-space log multiplier is shared by all classes at this height.
        col = tl.where(c[None,:]==17,17+(v%Z)[:,None],c[None,:])
        src = ((i//Z)*5+k)*33
        factor = tl.load(update+src[:,None]+col,valid & (i[:,None]>=0),0.).to(tl.float32)
        if FIXED:
            ref_shift = tl.load(base+k*33+col,valid & (i[:,None]>=0),0.)
            joint = scores*tl.exp(ref_shift)
        scores *= tl.exp(factor)
    if FIXED:
        if MODE!=7:
            ref_bias = tl.load(ref+40+c,c<18,0.)
            joint = (ref_world+ref_local)*ref_bias[None,:]
        free = tl.argmax(tl.where(valid,joint,-1.),1)==17
        label = tl.argmax(tl.where(valid & (c[None,:]<17),scores,-1.),1)
        cls = tl.where(free,17,label)
    else:
        cls = tl.argmax(tl.where(valid,scores,-1.),1)
    tl.store(labels+k*N+v,cls,v<N)


@torch.no_grad()
def prepare(head):
    w = head.routes.softmax(1)
    if head.mode=='current':
        w = torch.stack([w[:,0],torch.zeros_like(w[:,0]),w[:,1],torch.zeros_like(w[:,1])],1)
    if w.shape[1]==3:
        w = torch.nn.functional.pad(w,(0,1))
    s = head.agreement.index_select(-1,head.groups).flatten(1)
    if head.mode in ('release','cdf','pruned'):
        s = s.sigmoid()
    direction = head.direction.index_select(-1,head.groups).flatten(1)
    table = torch.cat((w,s,head.bias.exp()[None,:].expand(5,-1),direction),1)
    if table.shape!=(5,94) or not torch.isfinite(table).all():
        raise ValueError('Invalid path coefficients')
    if hasattr(head,'update'):
        if head.mode!='dual' or hasattr(head,'occupancy') or head.training:
            raise ValueError('A pillar update requires a frozen dual path')
        return table.contiguous(),7,getattr(head,'mask_shift',None),head.update
    base = prepare(head.occupancy)[0] if hasattr(head,'occupancy') else None
    modes = {'contrast':1,'flux':2,'unsigned':2,'release':3,'current':4,'cdf':5,'pruned':6}
    return table.contiguous(), modes.get(head.mode,0), base


def predict(obs,delta,config,first=False):
    previous,now = obs[:2]
    params,mode,base = config[:3]
    nx,ny,nz,c = now.shape
    if not now.is_cuda or c!=18 or any(x.shape!=now.shape or x.device!=now.device or
            x.dtype!=torch.float16 or not x.is_contiguous() for x in obs[:2]):
        raise ValueError('Expected contiguous CUDA FP16 probabilities in XYZC order')
    visibility = None
    if mode in (5,6):
        if len(obs)!=3:
            raise ValueError('Missing ray visibility')
        visibility = obs[2]
        if (visibility.shape!=(nx,ny,nz,2) or visibility.dtype!=torch.float32 or
                visibility.device!=now.device or not visibility.is_contiguous()):
            raise ValueError('Expected aligned XYZ ray visibility')
    for p,width in ((params,94),(base,33 if mode==7 else 94)):
        if p is not None and (p.dtype!=torch.float32 or p.shape!=(5,width) or p.device!=now.device
                or not p.is_contiguous()):
            raise ValueError('Invalid prepared parameters')
    if params is None:
        raise ValueError('Missing parameters')
    n = nx*ny*nz
    with torch.cuda.device(now.device):
        delta,forecast = unpack(delta)
        maps = index_maps([np.eye(4),delta],nx,ny,now.device,forecast)
        update = None
        if mode==7:
            from tools.eval.arrival_head import features
            if nz!=16:
                raise ValueError('Expected 16 heights')
            x = features(obs,maps[0,1],first)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                update = config[3](x.unsqueeze(0)).contiguous()
            if update.shape!=(1,nx,ny,5,33):
                raise ValueError('Unexpected pillar update')
        labels = torch.empty((5,nx,ny,nz),dtype=torch.uint8,device=now.device)
        _paths[(triton.cdiv(n,64),5)](previous,now,maps,params,base,visibility,update,labels,n,nz,64,mode,first,base is not None)
        return labels
