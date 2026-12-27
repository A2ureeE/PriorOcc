"""One pass over the deployed alternatives, scores and label choice."""
import torch
import triton
import triton.language as tl
from tools.eval.path_kernel import _read
from tools.eval import choice_v312 as model


def prepare(module):
    r,bias,w = module.coefficients()
    if module.training or not all(torch.isfinite(v).all() for v in (r,bias,w)):
        raise ValueError('Freeze the shared posterior before timing')
    if module.arm=='plain' and w.count_nonzero():
        raise ValueError('Invalid fixed baseline')
    if module.arm=='coverage' and w[:,:,6:9].count_nonzero():
        raise ValueError('Category leaked into coverage')
    if module.arm=='blind' and w[:,:,6:].count_nonzero():
        raise ValueError('Prior leaked into spatial control')
    return torch.cat([bias[None].expand(5,18),r,w.view(5,44)],1).contiguous()


@triton.jit
def _front(Cue,v,c):
    parent = (v//6400)*800+(v//16%200//2)*8+v%16//2
    return tl.load(Cue+parent[:,None]*20+c[None,:],
                   (v[:,None]>=0)&(c[None,:]<17),0.).to(tl.float32)


@triton.jit
def _reliability(P,x,b,y,q,g,W):
    free = tl.sum(tl.where(tl.arange(0,32)[None,:]==17,x,0.),1)
    z = tl.load(W)*x+tl.load(W+1)*b+tl.load(W+2)*(x*b)
    z += tl.load(W+3)*y+tl.load(W+4)*(x*y)+tl.load(W+5)*free[:,None]
    z += q*(tl.load(W+6)+tl.load(W+7)*x+tl.load(W+8)*b)
    z += g[:,None]*(tl.load(W+9)+tl.load(W+10)*x)
    return P*tl.exp(8.*tl.sigmoid(z*.5)-4.)


@triton.jit
def _decode(Previous,Now,Maps,Link1,Field1,Link2,Field2,Cue,W,Output,
            Cold:tl.constexpr,Move:tl.constexpr,Step:tl.constexpr):
    k = tl.program_id(1)
    v = tl.program_id(0)*Step+tl.arange(0,Step)
    c = tl.arange(0,32)
    ok = (v[:,None]<640000)&(c[None,:]<18)
    table = Maps+k*120000+v//16
    i = tl.load(table)*16+v%16
    a = _read(Now,i,c,ok)
    u = _read(Now,v,c,ok)
    if Cold:
        b = tl.zeros((Step,32),tl.float32)
        d = tl.zeros((Step,32),tl.float32)
    else:
        j = tl.load(table+40000)*16+v%16
        b = _read(Previous,j,c,ok)
        d = _read(Previous,v,c,ok)
        if Move:
            if k>0:
                row = tl.load(Link1+(k-1)*40000+i//16,i>=0,-1)
                shifted = _read(Field1,row*16+v%16,c,ok)
                a = tl.where(row[:,None]>=0,shifted,a)
            last = tl.load(Link2+k*40000+j//16,j>=0,-1)
            aligned = _read(Field2,last*16+v%16,c,ok)
            b = tl.where(last[:,None]>=0,aligned,b)
    q = _front(Cue,i,c)
    z = _front(Cue,v,c)
    g = tl.sqrt(tl.sum(q*q,1))
    r = tl.sqrt(tl.sum(z*z,1))
    cfg = W+66*k
    sa,sb,su,sd = tl.sqrt(a),tl.sqrt(b),tl.sqrt(u),tl.sqrt(d)
    score = tl.load(cfg+18)*_reliability(a,sa,sb,su,q,g,cfg+22)
    if not Cold:
        score += tl.load(cfg+19)*_reliability(b,sb,sa,sd,q,g,cfg+33)
    score += tl.load(cfg+20)*_reliability(u,su,sd,sa,z,r,cfg+44)
    if not Cold:
        score += tl.load(cfg+21)*_reliability(d,sd,su,sb,z,r,cfg+55)
    score *= tl.load(cfg+c,c<18,0.)[None,:]
    label = tl.argmax(tl.where(ok,score,-1.),1)
    tl.store(Output+k*640000+v,label)


def predict(now,previous,maps,first,second,cue,table,cold=False):
    if (now.shape!=(200,200,16,18) or previous.shape!=now.shape or maps.shape!=(5,3,40000) or
            cue.shape!=(80000,20) or table.shape!=(5,66) or now.dtype!=torch.float16 or
            previous.dtype!=now.dtype or cue.dtype!=now.dtype or maps.dtype!=torch.int32 or
            table.dtype!=torch.float32 or not now.is_cuda or (first is None)!=(second is None)
            or (cold and first is not None) or
            any(x.device!=now.device or not x.is_contiguous() for x in (now,previous,maps,cue,table))):
        raise ValueError('Unpaired class observations, image prior or motion')
    links,output = [],now.new_empty((5,200,200,16),dtype=torch.uint8)
    for i,shift in enumerate((first,second)):
        if shift is not None:
            if (shift.lookup.shape!=(4+i,40000) or shift.field.shape[1:]!=(16,18)
                    or shift.lookup.dtype!=torch.int32 or shift.field.dtype!=now.dtype
                    or any(v.device!=now.device or not v.is_contiguous() for v in shift)):
                raise ValueError('Unregistered transfer')
            links.extend([shift.lookup,shift.field if len(shift.field) else now])
        else:
            links.extend([maps,now])
    _decode[(640000//32,5)](previous,now,maps,*links,cue,table,output,cold,first is not None,32,
                            num_warps=4)
    return output


def verify(labels,now,previous,maps,first,second,cue,module,cold):
    ids = torch.arange(0,640000,71,device=now.device)[None].expand(5,-1)
    x = model.rows(now,previous,maps,first,second,ids,cold)
    q = model.hints(cue,maps,ids)
    scores = module(x,q)
    check = labels.view(5,-1).gather(1,ids)
    changed = check!=scores.argmax(-1)
    regret = scores.amax(-1)-scores.gather(2,check.long()[...,None]).squeeze(2)
    worst = float(regret.max())
    if changed.sum()>2 or worst>1.e-5:
        raise ValueError(f'Invalid decision {int(changed.sum())} {worst}')
    return dict(count=ids.numel(),mismatch=int(changed.sum()),max_regret=worst)
