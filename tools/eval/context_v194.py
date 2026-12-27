"""Tie local recognition and broad context to the same depth-conditional classifier."""
import torch
import torch.nn.functional as F

RULES = {'local_rgb':(False,0), 'row_flat':(True,0), 'row_far':(True,1),
         'row_near':(True,-1), 'row_shift':(True,2)}


def mean_others(scores):
    if scores.ndim!=4 or scores.shape[-1]<2:
        raise ValueError('Expected multiple image columns')
    return (scores.sum(-1,keepdim=True)-scores)/(scores.shape[-1]-1)


def centred_depth(p):
    """Signed midpoint of the depth CDF, with zero expectation under p."""
    v = p.detach()
    return 2*v.cumsum(1)-v-1


def split(scores,mode):
    """Exactly one local projection per arm. A row can borrow no value from its own cell."""
    context,sign = RULES[mode]
    if scores.ndim!=4 or scores.shape[1]!=(34 if context else 17):
        raise ValueError('Unexpected local classification shape')
    local = scores[:,:17]
    if not context:
        return local,None
    row = mean_others(scores[:,17:])
    if sign==2:
        row = row.roll(row.size(2)//2,2)
    return local,row


def combine(predicted,scores,mode,gain):
    """Preserve p(d), change the class anchor, and optionally append one rank-one term.

    For gain >= .5 the correction is exactly local + (1 + sign * centred_depth) * row.
    A small or negative old gain is a reason to shrink, not invert the background term.
    """
    dp,sv,alpha,u,v = predicted
    local,row = split(scores,mode)
    if row is None:
        return dp,sv+local,alpha,u,v
    sign = RULES[mode][1]
    sv = sv+(local+row)
    if sign==0:
        return dp,sv,alpha,u,v
    relative = centred_depth(dp).reshape(-1,1)
    gain_safe = torch.where(gain.abs()>=.5,gain,torch.where(gain<0,-.5,.5))
    feature = row.movedim(1,-1).reshape(-1,1,17)/gain_safe
    return dp,sv,alpha,torch.cat([u,relative*(1 if sign==2 else sign)],1),torch.cat([v,feature],1)


class CameraPrior(torch.nn.Module):
    def __init__(self,extended):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(34 if extended else 17,256,1,1))

    def forward(self,features,predicted,mode,gain):
        if (mode not in RULES or features.shape[1:]!=(256,16,44) or
                predicted[0].shape!=(len(features),88,16,44)):
            raise ValueError('Unexpected camera grid or prior mode')
        # The shared head group uses 0.003 vs 0.0001 for the spatial group.
        # Scale this new image projection once. No additional learned scale.
        scores = F.conv2d(features.float(),self.weight/30.)
        return combine(predicted,scores,mode,gain)
