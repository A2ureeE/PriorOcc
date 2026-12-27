"""Keep a bounded causal state in the previous-observation slot."""
import torch
import triton
import triton.language as tl

MODES = ('equal','similar','support','image','reverse')


@triton.jit
def _state(P,H,Cue,Addr,Links,Field,Out,Move:tl.constexpr,Mode:tl.constexpr,Step:tl.constexpr):
    voxel = tl.program_id(0)*Step+tl.arange(0,Step)
    col = voxel//16
    c = tl.arange(0,32)
    old = tl.load(Addr+col)
    site = old*16+voxel%16
    p = tl.load(P+voxel[:,None]*18+c[None,:],c[None,:]<18,0.).to(tl.float32)
    h = tl.load(H+site[:,None]*18+c[None,:],(old[:,None]>=0)&(c[None,:]<18),0.).to(tl.float32)
    if Move:
        code = tl.load(Links+old,old>=0,-1)
        idx = code*16+voxel%16
        q = tl.load(Field+idx[:,None]*18+c[None,:],(code[:,None]>=0)&(c[None,:]<18),0.).to(tl.float32)
        h = tl.where(code[:,None]>=0,q,h)
    a = p/tl.maximum(tl.sum(p,1),1.e-12)[:,None]
    b = h/tl.maximum(tl.sum(h,1),1.e-12)[:,None]
    if Mode==0:
        mix = tl.full((Step,),.5,tl.float32)
    elif Mode==1:
        mix = .5*tl.sum(tl.sqrt(a*b),1)
    else:
        small = (voxel//6400)*800+(col%200//2)*8+(voxel%16//2)
        prior = tl.load(Cue+20*small[:,None]+c[None,:],c[None,:]<17,0.).to(tl.float32)
        if Mode==2:
            weight = tl.sqrt(tl.sum(prior*prior,1))
            occ = tl.sum(tl.where(c[None,:]<17,a,0.),1)
            hist = tl.sum(tl.where(c[None,:]<17,b,0.),1)
            contrast = weight*(tl.sqrt(hist)-tl.sqrt(occ))
        else:
            contrast = tl.sum(prior*(tl.sqrt(b)-tl.sqrt(a)),1)
        if Mode==4:
            mix = .5*(1.-contrast)
        else:
            mix = .5*(1.+contrast)
    f = tl.minimum(tl.maximum(mix,0.),1.)
    # A convex sum preserves mass. Keep the current sample exactly on holes.
    result = tl.where(old[:,None]>=0,a+f[:,None]*(b-a),p)
    tl.store(Out+voxel[:,None]*18+c[None,:],result,c[None,:]<18)


def update(current,previous,cue,address,history,mode='equal'):
    dev = current.device
    if (mode not in MODES or address.shape!=(40000,) or address.dtype!=torch.int32
            or cue.shape!=(80000,20) or current.shape!=(200,200,16,18) or current.shape!=previous.shape
            or not dev.type=='cuda' or any(v.dtype!=torch.float16 for v in (current,previous,cue))
            or any(v.device!=dev or not v.is_contiguous() for v in (current,previous,cue,address))):
        raise ValueError('Expected the current calibrated grid and the registered previous state')
    if history is not None and (history.lookup.shape!=(5,40000) or history.lookup.dtype!=torch.int32 or
                                history.field.shape[1:]!=(16,18) or history.field.dtype!=torch.float16 or
                                any(v.device!=dev or not v.is_contiguous() for v in history)):
        raise ValueError('Need the observed alignment at time zero')
    active = history is not None and len(history.field)>0
    indices = history.lookup if active else address
    data = history.field if active else previous
    out = torch.empty_like(current)
    _state[(640000//64,)](current,previous,cue,address,indices,data,out,active,MODES.index(mode),64)
    return out


def reference(current,previous,cue,mode):
    if mode not in MODES or current.shape!=previous.shape or cue.shape!=(*current.shape[:-1],17):
        raise ValueError('Unmatched evidence')
    a,b = [p.float()/p.float().sum(-1,keepdim=True).clamp_min(1.e-12) for p in (current,previous)]
    if mode=='equal':
        return .5*(a+b)
    if mode=='similar':
        mix = (a*b).sqrt().sum(-1,keepdim=True)*.5
    else:
        q = cue.float()
        if mode=='support':
            x,y = [v[...,:17].sum(-1,keepdim=True).sqrt() for v in (a,b)]
            contrast = q.square().sum(-1,keepdim=True).sqrt()*(y-x)
        else:
            contrast = (q*(b[...,:17].sqrt()-a[...,:17].sqrt())).sum(-1,keepdim=True)
        mix = .5*(1.+(-contrast if mode=='reverse' else contrast))
    return a+mix.clamp(0.,1.)*(b-a)


def check(out,now,past,cue,addr,history,mode):
    take = torch.arange(0,640000,59,device=out.device)
    index = addr[take//16].long()
    z = take%16
    b = past.view(-1,16,18)[index.clamp_min(0),z]
    if history is not None and len(history.field):
        key = history.lookup[0,index.clamp_min(0)].long()
        b = torch.where((key>=0)[:,None],history.field[key.clamp_min(0),z],b)
    a = now.view(-1,18)[take]
    q = cue.view(100,100,8,20)[take//6400,(take//16%200)//2,z//2,:17]
    need = torch.where((index>=0)[:,None],reference(a,b,q,mode),a.float())
    actual = out.view(-1,18)[take].float()
    torch.testing.assert_close(actual,need,atol=.0005,rtol=0.)
    if actual.min()<0 or (actual.sum(1)-1.).abs().max()>.001 or not torch.isfinite(actual).all():
        raise ValueError('Invalid propagated state')
    return float((actual-need).abs().max())
