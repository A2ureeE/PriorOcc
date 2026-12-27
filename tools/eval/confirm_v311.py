"""How much of a registered state can be confirmed by the front image?"""
import torch
import triton
import triton.language as tl

CASES = ('class_mass','class_max','space_mass','space_max','support','project','wrong','opposite',
         'project_class','project_space')


def amount(p,m,q,free_difference=None):
    """Projection onto the conditional simplex segment, weighted by image support."""
    if p.shape!=m.shape or q.shape!=p.shape or p.shape[-1]!=17:
        raise ValueError('Unpaired conditional evidence')
    d = m-p
    g = q.sum(-1,keepdim=True).clamp(0.,1.)
    denom = d.square().sum(-1,keepdim=True)
    if free_difference is not None:
        denom = denom+free_difference.square()
    return torch.minimum(((q-g*p)*d).sum(-1,keepdim=True).clamp_min(0.)/denom.clamp_min(1.e-12),g)


def replace(cls,occupancy,maximum):
    u,v = cls[...,:17],occupancy[...,:17]
    measure = lambda x:x.amax(-1,keepdim=True) if maximum else x.sum(-1,keepdim=True)
    a,b = measure(u),measure(v)
    w = torch.where(a>0.,u*(b/a.clamp_min(1.e-12)),v)
    p = torch.cat((w,occupancy[...,17:]),-1)
    return p/p.sum(-1,keepdim=True).clamp_min(1.e-12)


def reference(p,m,cue,arm):
    if arm not in CASES or p.shape!=m.shape or cue.shape!=(*p.shape[:-1],17):
        raise ValueError('Missing current or historical observations')
    p,m = [x.float()/x.float().sum(-1,keepdim=True) for x in (p,m)]
    if arm.startswith('class_'):
        return replace(m,p,arm.endswith('_max'))
    if arm.startswith('space_'):
        return replace(p,m,arm.endswith('_max'))
    q = cue.float().square()
    a,b = [x[...,:17]/x[...,:17].sum(-1,keepdim=True).clamp_min(1.e-12) for x in (p,m)]
    g = q.sum(-1,keepdim=True).clamp(0.,1.)
    t = amount(a,b,q,p[...,17:]-m[...,17:])
    if arm=='support':
        t = g
    elif arm=='opposite':
        t = g-t
    r = p+t*(m-p)
    if arm=='project_class':
        return replace(r,p,True)
    if arm=='project_space':
        return replace(p,r,True)
    return r


@triton.jit
def _pull(P,M,Cue,Output,Mode:tl.constexpr,Step:tl.constexpr):
    i = tl.program_id(0)*Step+tl.arange(0,Step)
    c = tl.arange(0,32)
    j = i[:,None]*18+c[None,:]
    p = tl.load(P+j,c[None,:]<18,0.).to(tl.float32)
    m = tl.load(M+j,c[None,:]<18,0.).to(tl.float32)
    p = p/tl.sum(p,1)[:,None]
    m = m/tl.sum(m,1)[:,None]
    if Mode<4:
        r = m
    else:
        parent = (i//6400)*800+(i//16%200//2)*8+i%16//2
        x = tl.load(Cue+20*parent[:,None]+c[None,:],c[None,:]<17,0.).to(tl.float32)
        q = x*x
        g = tl.minimum(tl.sum(q,1),1.)
        if Mode==4:
            t = g
        else:
            a = tl.where(c[None,:]<17,p,0.)
            b = tl.where(c[None,:]<17,m,0.)
            a = a/tl.maximum(tl.sum(a,1),1.e-12)[:,None]
            b = b/tl.maximum(tl.sum(b,1),1.e-12)[:,None]
            d = b-a
            u = tl.sum((q-g[:,None]*a)*d,1)
            free = tl.sum(tl.where(c[None,:]==17,p-m,0.),1)
            v = tl.sum(d*d,1)+free*free
            t = tl.minimum(tl.maximum(u,0.)/tl.maximum(v,1.e-12),g)
            if Mode==7:
                t = g-t
        r = p+(m-p)*t[:,None]
    if Mode<4 or Mode>=8:
        if Mode<2 or Mode==8:
            cat = tl.where(c[None,:]<17,r,0.)
            occ = p
        else:
            cat = tl.where(c[None,:]<17,p,0.)
            occ = r
        fg = tl.where(c[None,:]<17,occ,0.)
        if Mode==0 or Mode==2:
            scale = tl.sum(cat,1)
            goal = tl.sum(fg,1)
        else:
            scale = tl.max(cat,1)
            goal = tl.max(fg,1)
        use = cat*(goal/tl.maximum(scale,1.e-12))[:,None]
        result = tl.where((c[None,:]<17)&(scale[:,None]>0.),use,occ)
        r = result/tl.sum(result,1)[:,None]
    tl.store(Output+j,r,c[None,:]<18)


def blend(p,m,cue,arm,check=False):
    if (arm not in CASES or p.shape!=(200,200,16,18) or p.shape!=m.shape or cue.shape!=(80000,20)
            or not p.is_cuda or any(x.dtype!=torch.float16 or x.device!=p.device or not x.is_contiguous()
                                     for x in (p,m,cue))):
        raise ValueError('Expected calibrated full grids and one compact image')
    out = torch.empty_like(p)
    mode = CASES.index(arm)
    _pull[(640000//64,)](p,m,cue,out,5 if mode==6 else mode,64)
    if check:
        i = torch.arange(0,640000,53,device=p.device)
        a,b,y = [x.view(-1,18)[i] for x in (p,m,out)]
        q = cue[(i//6400)*800+(i//16%200//2)*8+i%16//2,:17]
        target = reference(a,b,q,arm)
        torch.testing.assert_close(y.float(),target,atol=.00055,rtol=0.)
        if not torch.isfinite(y).all() or y.min()<0. or (y.float().sum(1)-1.).abs().max()>.001:
            raise ValueError('Invalid updated observation')
    return out
