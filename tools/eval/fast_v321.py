"""Fuse the two uses of the common spatial volume without changing their semantics."""
import torch
import triton
import triton.language as tl

from tools.eval.path_kernel import _read


@triton.jit
def _column(Raw,Shift,Motion,Output):
    column = tl.program_id(0)
    z = tl.arange(0,16)
    c = tl.arange(0,32)
    pos = column*16+z
    slot = (column//400)*800+(column%200//2)*8+z//2
    valid = c[None,:] < 18
    addr = pos[:,None]*18+c[None,:]
    raw = tl.load(Raw+addr,valid,-float('inf')).to(tl.float32)
    score = tl.exp(raw-tl.max(raw,1)[:,None])
    p = (score/tl.sum(score,1)[:,None]).to(tl.float16).to(tl.float32)
    mobile = ((c>=2)&(c<=7))|(c==9)|(c==10)
    cls = tl.argmax(p,1)
    seen = tl.sum((cls[:,None]==c[None,:]).to(tl.int32),0)>0
    peak = tl.max(p,0)
    which = tl.argmax(tl.where(mobile&seen,peak,0.),0)
    code = tl.where(which==0,0,tl.where(which<8,which-1,which-2))
    height = tl.sum(tl.where(mobile[None,:],p,0.),1)
    tl.store(Motion+column*25,code)
    tl.store(Motion+column*25+tl.where(c<8,c-1,c-2),peak,mobile)
    tl.store(Motion+column*25+9+z,height)
    shift = tl.load(Shift+slot[:,None]*17+c[None,:],c[None,:]<17,0.)
    adjusted = raw+shift
    h = tl.exp(adjusted-tl.max(adjusted,1)[:,None])
    tl.store(Output+addr,h/tl.sum(h,1)[:,None],valid)


def observe(raw,shift):
    if (raw.shape!=(200,200,16,18) or not raw.is_cuda or shift.device!=raw.device
            or raw.dtype not in (torch.float16,torch.float32) or shift.dtype!=torch.float32
            or shift.shape!=(80000,17) or not shift.is_contiguous()):
        raise ValueError('Unpaired camera and decoded predictions')
    out = raw.new_empty(raw.shape,dtype=torch.float16)
    motion = out.new_empty((200,200,25))
    _column[(40000,)](raw.contiguous(),shift,motion,out,num_warps=2)
    return out,motion


@triton.jit
def _moving(Next,old,now,maps,coeffs,base,lookup,field,prior_lookup,prior_field,labels,N:tl.constexpr,Z:tl.constexpr,B:tl.constexpr):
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
    if k==0:
        # The current map is identity. Keep the exact FP16 observation outside the previous view.
        outside = tl.load(now+v[:,None]*18+c[None,:],valid&(j[:,None]<0),0.).to(tl.float32)
        saved = tl.where(j[:,None]>=0,a+.5*(b-a),outside)
        tl.store(Next+v[:,None]*18+c[None,:],saved,valid)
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


def predict(previous,now,maps,head,update,history):
    coeff,mode,base = head
    nx,ny,nz,c = now.shape
    if (nx!=200 or ny!=200 or nz!=16 or mode!=2 or base is None or c!=18 or previous.shape!=now.shape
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
    saved = torch.empty_like(now)
    _moving[(triton.cdiv(n,64),5)](saved,previous,now,maps,coeff,base,update.lookup,field,
                                   history.lookup,prior_field,out,n,nz,64)
    return out,saved
