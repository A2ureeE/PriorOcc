"""Local compatibility between a transported endpoint gradient and its real donor.

The observed labels live only at the loss boundary, after every trajectory
and probability has been produced. The inference model is unchanged.
"""
import torch


def local(prob,gradient,label):
    if (prob.shape!=gradient.shape or prob.ndim!=2 or prob.shape[1]!=18 or
            label.ndim!=1 or label.shape[0]!=len(prob)):
        raise ValueError('Need one label and one gradient per current observation')
    with torch.no_grad():
        p = prob.float()
        g = gradient.float()
        h = p*(g-(p*g).sum(1,keepdim=True))
        visible = (label>=0)&(label<18)
        dot = (h*p).sum(1)-h.gather(1,label.long().clamp(0,17)[:,None]).squeeze(1)
        conflict = visible&(dot<0.)
        magnitude = h.square().sum(1)
        masks = torch.stack((visible&(label!=17),label==17,~visible))
        live = masks&(magnitude>0.)
        flagged = masks&conflict
        values = torch.stack((live.sum(1),flagged.sum(1),(masks*magnitude).sum(1),
                              (flagged*magnitude).sum(1)),1)
    return conflict,values


def remove(prob,gradient,mask):
    """A zero-valued term cancels selected incoming derivatives only at the donor."""
    if mask.dtype!=torch.bool or mask.shape!=(len(prob),):
        raise ValueError('Expected one transport decision per donor')
    return ((prob.detach()-prob)*gradient.detach()*mask[:,None]).sum()


def terms(sem,occ,y,mass,weighted):
    high,empty = occ[:,:17].amax(1),occ[:,17]
    probability = torch.where(y==17,empty,high)/(empty+high).clamp_min(1.e-10)
    belief = sem.gather(1,y.clamp_max(16)[:,None]).squeeze(1)/sem.sum(1).clamp_min(1.e-10)
    mask = -mass*probability.clamp_min(1.e-10).log()
    category = -mass*weighted[y]*belief.clamp_min(1.e-10).log()
    return mask,category
