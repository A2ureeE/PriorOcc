"""Locate a previous observation from its camera evidence, before updating history."""
import numpy as np
import torch
import triton
import triton.language as tl

from tools.eval import ego_motion

MODES = ('linear','image','wrong','reverse','space','pick','wrong_pick')


def addresses(pose,address):
    delta = ego_motion.unpack(pose)[0]
    inv = np.linalg.inv(ego_motion.fc.planar(delta))
    index = torch.arange(40000,device=address.device)
    source = torch.as_tensor(inv[:2],device=index.device)
    xy = torch.stack((index//200,index%200),1).double()-99.5
    grid = xy@source[:,:2].T + source[:,2]/.4 + 99.5
    low = grid.floor()
    frac = (grid-low).float()
    x,y = frac.unbind(1)
    coeff = torch.stack(((1.-x)*(1.-y),(1.-x)*y,x*(1.-y),x*y),1)
    shifts = index.new_tensor([[0,0],[0,1],[1,0],[1,1]])
    pts = (low.long()[:,None,:]+shifts[None,:,:]).clamp(0,199)
    cols = (200*pts[:,:,0]+pts[:,:,1]).int()
    return cols,coeff,address


@triton.jit
def _step(Past,Now,Cue,Cols,W,Mask,Link,Field,Out,Mode:tl.constexpr,Active:tl.constexpr,B:tl.constexpr):
    v = tl.program_id(0)*B+tl.arange(0,B)
    col,z = v//16,v%16
    valid = tl.load(Mask+col)>=0
    c = tl.arange(0,32)
    raw = tl.load(Now+v[:,None]*18+c[None,:],c[None,:]<18,0.).to(tl.float32)
    now = raw/tl.maximum(tl.sum(raw,1),1.e-12)[:,None]
    if Mode==1 or (Mode==3 or Mode==5):
        parent = (v//6400)*800+(col%200//2)*8+z//2
        q = tl.load(Cue+parent[:,None]*20+c[None,:],c[None,:]<17,0.).to(tl.float32)
        mass = q*q
        absent = tl.maximum(1.-tl.sum(mass,1),0.)
    total = tl.zeros((B,32),tl.float32)
    base = tl.zeros((B,),tl.float32)
    for k in tl.static_range(4):
        row = tl.load(Cols+4*col+k)
        w = tl.load(W+4*col+k)
        h = tl.load(Past+(row*16+z)[:,None]*18+c[None,:],c[None,:]<18,0.).to(tl.float32)
        if Active:
            link = tl.load(Link+row)
            f = tl.load(Field+(link*16+z)[:,None]*18+c[None,:],
                        (c[None,:]<18)&(link[:,None]>=0),0.).to(tl.float32)
            h = tl.where(link[:,None]>=0,f,h)
        h = h/tl.maximum(tl.sum(h,1),1.e-12)[:,None]
        if Mode==1 or Mode==5:
            w *= tl.maximum(absent+tl.sum(mass*h,1),1.e-8)
        elif Mode==3:
            w *= tl.maximum(1.-tl.sum(mass*h,1),1.e-8)
        elif Mode==4:
            w *= tl.maximum(tl.sum(now*h,1),1.e-8)
        if Mode==5:
            total = tl.where((w>base)[:,None],h,total)
            base = tl.maximum(w,base)
        else:
            total += w[:,None]*h
            base += w
    if Mode!=5:
        total /= tl.maximum(base,1.e-15)[:,None]
    updated = tl.where(valid[:,None],now+.5*(total-now),raw)
    tl.store(Out+v[:,None]*18+c[None,:],updated,c[None,:]<18)


def update(mode,now,past,cue,table,history):
    if mode not in MODES or now.shape!=(200,200,16,18) or cue.shape!=(80000,20) or past.shape!=now.shape:
        raise ValueError('Invalid semantic update')
    cols,w,mask = table
    if (not now.is_cuda or cols.shape!=(40000,4) or w.shape!=cols.shape or mask.shape!=(40000,)
            or cols.dtype!=torch.int32 or mask.dtype!=torch.int32 or w.dtype!=torch.float32
            or any(v.dtype!=torch.float16 for v in [now,past,cue])
            or any(v.device!=now.device or not v.is_contiguous() for v in [now,past,cue,cols,w,mask])):
        raise ValueError('Misaligned update tensors')
    move = history is not None and len(history.field)>0
    if move and (history.lookup.shape!=(5,40000) or history.field.shape[1:]!=(16,18)
                 or history.lookup.dtype!=torch.int32 or history.field.dtype!=torch.float16
                 or any(v.device!=now.device or not v.is_contiguous() for v in history)):
        raise ValueError('Mismatched moved observations')
    key = history.lookup if move else mask
    value = history.field if move else past
    code = 1 if mode=='wrong' else 5 if mode=='wrong_pick' else MODES.index(mode)
    out = torch.empty_like(now)
    _step[(640000//64,)](past,now,cue,cols,w,mask,key,value,out,code,move,64,num_warps=4)
    return out


def blend(mode,now,candidates,weights,cue):
    if (mode not in MODES or candidates.shape!=(len(now),4,18) or now.shape[1:]!=(18,)
            or cue.shape!=(len(now),17) or weights.shape!=(len(now),4)):
        raise ValueError('One anchor and four historical neighbours per voxel required')
    normalize = lambda x:x.float()/x.float().sum(-1,keepdim=True).clamp_min(1.e-12)
    p,h = normalize(now),normalize(candidates)
    m = cue.float().square()
    common = (m[:,None]*h[:,:,:17]).sum(-1)
    if mode=='space':
        factor = (h*p[:,None]).sum(-1)
    elif mode=='reverse':
        factor = 1.-common
    elif mode=='linear':
        factor = torch.ones_like(weights)
    else:
        factor = (1.-m.sum(1,keepdim=True)).clamp_min(0.)+common
    w = weights.float()*factor.clamp_min(1.e-8)
    if mode.endswith('pick'):
        chosen = h[torch.arange(len(p),device=p.device),w.argmax(1)]
    else:
        chosen = (normalize(w)[:,:,None]*h).sum(1)
    return .5*(p+chosen)


def check(mode,out,now,previous,cue,table,history):
    ids = torch.arange(0,640000,59,device=now.device)
    col,z = ids//16,ids%16
    sites,w,addr = table
    index = sites[col].long()
    gathered = previous.view(40000,16,18)[index,z[:,None]]
    if history is not None and len(history.field)>0:
        link = history.lookup[0,index].long()
        moved = history.field[link.clamp_min(0),z[:,None]]
        gathered = torch.where((link>=0)[:,:,None],moved,gathered)
    p = now.view(-1,18)[ids]
    q = cue.view(100,100,8,20)[ids//6400,col%200//2,z//2,:17]
    expected = blend(mode,p,gathered,w[col],q)
    expected = torch.where((addr[col]>=0)[:,None],expected,p.float())
    actual = out.view(-1,18)[ids].float()
    torch.testing.assert_close(actual,expected,atol=.0005,rtol=0.)
    if (actual.min()<0. or (actual.sum(1)-1.).abs().max()>.001 or not actual.isfinite().all()):
        raise ValueError('Invalid probability field')
    return [len(ids),float((actual-expected).abs().max())]
