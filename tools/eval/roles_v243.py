"""Counterfactual readouts that leave binary geometry and timing untouched."""
import torch

MODES = ('fitted','raw','winner','sum','norm','average','partial','occupancy','calibrated_sum')


def roles(device):
    c = torch.arange(17,device=device)
    return ((c>=2)&(c<=7))|(c==9)|(c==10)


def labels(scores,bias,geometry):
    """Classify occupied cells. No ground truth or scene ID is accepted.

    The maximum and sum variants decide which role can make a prediction.
    The normalized variants preserve relative calibrated odds WITHIN each role
    while undoing the data-dependent change to the relative role masses.
    """
    if scores.ndim!=2 or scores.shape[1]!=17 or geometry.shape!=scores.shape or bias.shape!=(17,):
        raise ValueError('Expected 17 occupied classes')
    group = roles(scores.device)
    raw = scores*(-bias).exp()
    fg = scores.masked_fill(~group,-1.).argmax(1)
    bg = scores.masked_fill(group,-1.).argmax(1)
    def split(x):
        return (x*group).sum(1),(x*(~group)).sum(1)
    a,b = split(raw)
    x,y = split(scores)
    u,v = split(geometry)
    # A zero role has no legal candidate regardless of its multiplier.
    repair = torch.where(group[None],(a/x.clamp_min(1.e-30))[:,None],
                         (b/y.clamp_min(1.e-30))[:,None])
    mu = torch.where(group,(bias*group).sum()/group.sum(),(bias*(~group)).sum()/(~group).sum())
    return torch.stack([scores.argmax(1),raw.argmax(1),
                        torch.where(group[raw.argmax(1)],fg,bg),torch.where(a>b,fg,bg),
                        (scores*repair).argmax(1),(scores*repair*mu.exp()).argmax(1),
                        (scores*repair.sqrt()).argmax(1),torch.where(u>v,fg,bg),torch.where(x>y,fg,bg)])


def histogram(pred,ids,target,visible):
    """All unqueried points are predicted free, including visible ones."""
    if pred.ndim!=2 or pred.shape[1]!=len(ids) or visible.shape!=target.shape:
        raise ValueError('Incompatible shapes')
    g = target.flatten().long()
    tag = torch.where(visible.flatten().bool()&(g<18)&(g>=0),g,18)
    ix = tag[ids]
    den = torch.zeros(19,device=g.device,dtype=torch.int32)
    den.scatter_add_(0,tag,torch.ones_like(tag,dtype=den.dtype))
    counts = den.new_zeros((len(pred),19*18))
    counts.scatter_add_(1,18*ix[None]+pred,torch.ones_like(pred,dtype=den.dtype))
    counts = counts.view(len(pred),19,18)
    counts[:,:,17] += den[None]-counts.sum(-1).int()
    return counts[:,:18]
