"""Remove sample prevalence from the supervised error, without storing scene biases."""
import torch
from torch.nn import functional as F


def groups(z,y,w,batch):
    if z.shape[:-1]!=y.shape or z.shape[-1]!=18 or y.shape!=w.shape or z.ndim!=3:
        raise ValueError('Expected a batch of visible class logits and inclusion masses')
    if batch:
        return z.reshape(1,-1,18),y.reshape(1,-1),w.reshape(1,-1)
    return z,y,w


@torch.no_grad()
def match(z,y,w,mode,rounds=48):
    """IPF solution of the nuisance intercept, in float32 or higher precision.

    Hard zero targets remove unsupported classes. The total mass is normalized
    so tolerances do not depend on the chosen number of query points.
    """
    if mode not in ('frame','batch','empty'):
        raise ValueError('Unknown aggregation')
    z,y,w = groups(z,y,w,mode=='batch')
    w = w/w.sum(1,keepdim=True)
    if mode=='empty':
        live = torch.stack([z[:,:,:17].logsumexp(2),z[:,:,17]],2)
        target = (y==17).long()
    else:
        live,target = z,y
    ref = (F.one_hot(target,live.shape[-1])*w.unsqueeze(-1)).sum(1,keepdim=True)
    present = ref>0.
    base = live.masked_fill(~present,-torch.inf)
    shift = torch.zeros_like(ref)
    want = ref.clamp_min(1.e-25).log()
    for _ in range(rounds):
        total = ((base+shift).softmax(-1)*w.unsqueeze(-1)).sum(1,keepdim=True)
        diff = want-total.clamp_min(1.e-25).log()
        shift = shift+diff
        shift = shift-(shift*ref).sum(-1,keepdim=True)
    shift = shift.masked_fill(~present,-torch.inf)
    actual = ((live+shift).softmax(-1)*w.unsqueeze(-1)).sum(1,keepdim=True)
    residual = (actual-ref).abs().amax()
    if mode=='empty':
        shift = torch.cat((shift[:,:,:1].expand(-1,-1,17),shift[:,:,1:]),2)
    return shift,residual


def objective(z,y,w,mode,rounds=48):
    if mode=='direct':
        shift,residual = 0.,z.new_zeros(())
    else:
        shift,residual = match(z,y,w,mode,rounds)
    logq = (z+shift).log_softmax(-1)
    loss = -logq.gather(-1,y[:,:,None]).squeeze(-1)
    return (loss*w).mean(),residual
