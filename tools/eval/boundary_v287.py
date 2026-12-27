"""Class evidence for an eight-voxel cell, with geometry held fixed."""
import torch
from tools.eval import refine_v274 as old

METHODS = ('repeat','transport','flip','heightflip','planeflip','others','complement',
           'vacancy','uncertain','marginal','twice')


def apportion(s,weight):
    norm = weight.mean(1,keepdim=True)
    return s*torch.where(norm>0.,old.ratio(weight,norm),1.)


def reshape(method,s,p,a):
    """s is the supplied mass, not the square root stored by the readout."""
    if method=='transport':
        return a
    if method=='flip':
        return a.flip(1)
    if method in ('heightflip','planeflip'):
        z = a.view(-1,4,2,a.size(-1))
        return z.flip(2 if method=='heightflip' else 1).reshape_as(a)
    if method=='others':
        return (a.sum(1,keepdim=True)-a).clamp_min(0.)/7.
    current = p[:,:,:17]
    if method=='complement':
        return apportion(s,1.-current)
    if method=='vacancy':
        return apportion(s,p[:,:,17:18])
    if method=='uncertain':
        return apportion(s,(1.-current)*current)
    raise ValueError('Unknown cell transformation')


def marginal(p,repeat,trace,mod):
    """One iterative proportional fitting step across class, then position."""
    goal = mod(p.mean(1),trace)
    before = repeat.mean(1,keepdim=True)
    ratio = torch.where(before>0.,old.ratio(goal[:,None],before),1.)
    q = repeat*ratio
    return q/q.sum(2,keepdim=True).clamp_min(1.e-20)


def hints(trace,assigned):
    geom = trace[:,None,17:].expand(-1,8,-1)
    return torch.cat([assigned.clamp_min(0.).sqrt(),geom],2).half().float()


def process(plain,cue,mods,inspect=False):
    """Yield one full posterior at a time. Every t shares the same evidence."""
    if (plain.shape[-1]!=18 or cue.shape!=(plain[...,0].numel()//8,20)
            or any(m.mode!='only_prior' for m in mods)):
        raise ValueError('Incompatible tap')
    shape = plain.shape[:3]
    p = old.group(plain)
    trace = cue.float()
    source = trace[:,None,:17].square()
    repeat = trace[:,None].expand(-1,8,-1)
    full = [mod(p,repeat) for mod in mods]
    mass = old.allocate(source[:,0],p[:,:,:17])
    for key in METHODS:
        if key not in ('repeat','marginal','twice'):
            proposal = reshape(key,source,p,mass)
            if inspect:
                torch.testing.assert_close(proposal.mean(1),source[:,0],atol=2.e-6,rtol=2.e-5)
                if not torch.isfinite(proposal).all() or proposal.min()<0:
                    raise ValueError('Invalid semantic mass')
            expanded = hints(trace,proposal)
        for seed,mod in enumerate(mods):
            if key=='repeat':
                q = full[seed]
            elif key=='marginal':
                q = marginal(p,full[seed],trace,mod)
            elif key=='twice':
                q = mod(full[seed],repeat)
            else:
                q = mod(p,expanded)
            if inspect:
                torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,:,0]),rtol=0,atol=2.e-6)
                if q.min()<0.:
                    raise ValueError('Negative probability')
            yield key,seed,old.volume(q.half(),shape).contiguous()
