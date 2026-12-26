"""Keep a future vote from opposing the supervised *source* at training.

The forward pass is exactly the ordinary paired world / ego-relative query.
Operate only on the gathered current logits. A shared origin may receive
different future supervision from two transports. Split before summing it.
"""
import torch


MODES = ('stop','guard','project','free_only')


def compatible(logits,grad,source,*,geometry_only=False):
    """Output-space projection at the factorized class and vacancy logits.

    logits = (log_softmax(a), b). A semantic gradient h in log-probability
    coordinates reaches a as h-q*sum(h). A zero-sum correction can be added
    in either coordinate system. Unknown source labels are -1.
    """
    if logits.shape!=grad.shape or logits.shape[:-1]!=source.shape or logits.size(-1)!=18:
        raise ValueError('Expected source label per set of 18 scores')
    known = (source>=0)&(source<18)
    free = source==17
    gb = grad[...,17]
    # Sign of d CE / db is positive for an occupied source and negative for free.
    gb = torch.where(known & torch.where(free,gb>0,gb<0),0.,gb)
    h = grad[...,:17]
    if not geometry_only:
        q = logits[...,:17].softmax(-1)
        delta = q.clone()
        target = source.long().clamp(0,16).unsqueeze(-1)
        delta.scatter_add_(-1,target,torch.full_like(target,-1,dtype=q.dtype))
        g = h-q*h.sum(-1,keepdim=True)
        dot = (g*delta).sum(-1)
        norm2 = delta.square().sum(-1)
        factor = torch.where(known & ~free, dot.clamp_max(0)/norm2.clamp_min(1.e-16), 0.)
        h = h-factor[...,None]*delta
    return torch.cat((h,gb[...,None]),-1)


def route(mode,x,source,goal):
    """x is [batch, time, sample, route, class]. Step zero is untouched."""
    if mode not in MODES:
        raise ValueError('Unknown temporal source policy')
    if mode=='stop':
        return torch.cat([x[:,:1],x[:,1:].detach()],1)
    if mode=='guard':
        keep = (source<0)|(source==goal[...,None])
        keep[:,0] = True
        return torch.where(keep[...,None],x,x.detach())
    if x.requires_grad:
        original = x.detach()[:,1:]
        def hook(g):
            future = compatible(original,g[:,1:],source[:,1:],geometry_only=mode=='free_only')
            return torch.cat([g[:,:1],future],1)
        x.register_hook(hook)
    return x


def selected(mode,current,previous,maps,selected,gt,mask):
    b,nx,ny,nz,c = current.shape
    nstep = selected.shape[1]
    if (c!=18 or gt.shape!=mask.shape or gt.shape!=(b,nstep,nx,ny,nz)
            or maps.shape!=(b,nstep,3,nx*ny) or previous.shape!=current.shape):
        raise ValueError('Temporal input dimensions')
    xy,z = selected//nz,selected%nz
    bi = torch.arange(b,device=z.device)[:,None,None,None]
    def get(volume,slot):
        sites = maps[:,:,slot].gather(2,xy)
        uv = torch.stack((sites.clamp_min(0),xy),-1)
        xyz = bi,uv//ny,uv%ny,z[...,None]
        values = volume[xyz].float()
        if slot==0:
            source = gt[:,0][xyz].long()
            valid = mask[:,0][xyz] & (source>=0) & (source<18)
            valid[...,0] &= sites>=0
            source = source.masked_fill(~valid,-1)
            goal = gt.flatten(2).gather(2,selected).long()
            values = route(mode,values,source,goal)
        p = values.softmax(-1)
        return p[...,0,:]*(sites>=0)[...,None],p[...,1,:]
    a,u = get(current,0)
    v,d = get(previous.detach(),1)
    return torch.stack((a,v,u,d),3).transpose(0,1).reshape(nstep,-1,4,c)
