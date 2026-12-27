"""Training-only elimination of class errors explained by measured image support."""
import torch
from torch.nn import functional as F


def supports(q,mode):
    if q.ndim!=3 or q.size(2)!=17:
        raise ValueError('Expected 17 projected nonempty classes')
    if mode=='tight':
        return torch.zeros_like(q[:,:,:1].expand(-1,-1,18),dtype=torch.bool)
    if mode=='visible':
        return (q.amax(2,keepdim=True)>0.).expand(-1,-1,18)
    if mode not in ('first','second','shift'):
        raise ValueError('Unknown prior support')
    ids = q.topk(2 if mode=='second' else 1,dim=-1).indices
    selected = torch.zeros_like(q,dtype=torch.bool).scatter_(2,ids,True)
    return F.pad(selected&(q>0.),(0,1))


@torch.no_grad()
def offsets(z,y,w,support,rounds=192):
    """Solve the intercept by scaling and expose both marginal and relative error."""
    if (z.shape!=support.shape or z.size(2)!=18 or support.dtype!=torch.bool
            or z.shape[:2]!=y.shape or w.shape!=y.shape):
        raise ValueError('Mismatched class-conditional features')
    normal = w/w.sum(1,keepdim=True)
    gt = y+18*support.gather(-1,y[:,:,None]).squeeze(-1).long()
    target = (F.one_hot(gt,36)*normal[:,:,None]).sum(1,keepdim=True)
    # The same spatial logit exists in exactly one stratum at each pixel.
    # Work with 18-way logits, avoiding a second full prediction tensor.
    present = target>0.
    want = target.clamp_min(1.e-25).log()
    bias = torch.zeros_like(target).masked_fill(~present,-torch.inf)
    def at(x):
        return torch.where(support,x[:,:,18:],x[:,:,:18])
    def counts(b):
        probs = (z+at(b)).softmax(-1)*normal[:,:,None]
        return torch.cat((probs.masked_fill(support,0.).sum(1,keepdim=True),
                          probs.masked_fill(~support,0.).sum(1,keepdim=True)),2)
    for _ in range(rounds):
        seen = counts(bias)
        bias = bias+want-seen.clamp_min(1.e-25).log()
    error = (counts(bias)-target).abs()
    return at(bias),error.max(),(error/target.clamp_min(1.e-20)).max()


def loss(z,y,w,support,rounds=192):
    delta,absolute,relative = offsets(z,y,w,support,rounds)
    ce = -(z+delta).log_softmax(2).gather(2,y[:,:,None]).squeeze(2)
    return (ce*w).mean(),absolute,relative
