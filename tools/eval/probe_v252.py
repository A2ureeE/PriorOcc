"""Independent checks for the semantic assignment and a maximal stress control."""
import numpy as np
import torch


# Explicit class IDs, independent of the implementation under examination.
MOVING = (2,3,4,5,6,7,9,10)


def manual(depth,valid,scores,logits,loc,mode):
    """Numpy/float64 check using two conditional distributions and no delta.

    Reversed scores enter as 1 - score. Solve a saturated affine map on
    [0,1] by pinning either its lower end at zero or its upper end at one.
    """
    if mode not in ('paired','reverse','independent'):
        raise ValueError('Unknown replay')
    w,valid,u,z,loc = [x.detach().cpu().numpy() for x in (depth,valid,scores,logits,loc)]
    w = w.astype(np.float64)*valid
    u = u.astype(np.float64)
    z = z.astype(np.float64)
    q = np.exp(z-z.max(1,keepdims=True))
    q /= q.sum(1,keepdims=True)
    role = np.isin(np.arange(17),MOVING)
    fg = q[:,role].sum(1,keepdims=True)
    bg = q[:,~role].sum(1,keepdims=True)
    if mode=='reverse':
        u = 1.-u
    avg = (w*u).sum(1,keepdims=True)/np.maximum(1.e-40,w.sum(1,keepdims=True))
    probability = np.where(fg<=avg,fg*u/np.maximum(1.e-40,avg),
                           1.-bg*(1.-u)/np.maximum(1.e-40,1.-avg))
    if mode=='independent':
        probability = fg
    mobile = w*probability
    i,d = np.where(valid)
    joint = np.empty((len(i),17))
    joint[:,role] = mobile[i,d,None]*(q[:,role]/np.maximum(fg,1.e-40))[i]
    joint[:,~role] = (w-mobile)[i,d,None]*(q[:,~role]/np.maximum(bg,1.e-40))[i]
    x,y,z = np.unravel_index(loc[i,d],(200,200,16))
    pos = np.ravel_multi_index((x//2,y//2,z//2),(100,100,8))
    reduced = np.zeros((80000,17),np.float64)
    np.add.at(reduced,pos,joint)
    return mobile,reduced


def extreme(w,share,score,reverse=False):
    """Order all depths by their scores, fill the role budget from one side.

    Split at a single cutoff, preserving both original marginals. This
    deliberately exaggerates even very small score differences and does
    not imply that a learned score or a tied ordering is correct.
    """
    if w.ndim!=2 or share.shape!=(len(w),1) or score.shape!=w.shape:
        raise ValueError('Need a role budget per ray')
    ix = score.argsort(dim=1,descending=not reverse,stable=True)
    ordered = w.gather(1,ix)
    before = torch.nn.functional.pad(ordered[:,:-1].cumsum(1),(1,0))
    selected = torch.minimum(ordered,(w.sum(1,keepdim=True)*share-before).clamp_min(0))
    return torch.zeros_like(w).scatter_(1,ix,selected)


def fields(mobile,w,z,loc,valid):
    """Construct class mass directly from the two group-conditionals."""
    role = torch.tensor([c in MOVING for c in range(17)],device=z.device)
    i,d = torch.where(valid)
    qpos = z.masked_fill(~role,-torch.inf).softmax(1)
    qneg = z.masked_fill(role,-torch.inf).softmax(1)
    value = mobile[i,d,None]*qpos[i]+(w-mobile)[i,d,None]*qneg[i]
    a = loc[i,d]
    site = (a//6400)*800+(a%3200//32)*8+a%16//2
    return w.new_zeros((80000,17)).index_add_(0,site,value)


def conflict(w,mobile,score):
    """Check if the allocation correlates with the actual depth score per ray."""
    den = w.sum(1,keepdim=True)
    u = (w*score).sum(1,keepdim=True)/den.clamp_min(1.e-30)
    return ((score-u)*mobile).sum(1)


def miou(cm):
    """Fixed 17 classes. Empty or absent intersection contributes zero."""
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0)+cm.sum(1)-tp
    return float(np.mean(tp[:17]/np.maximum(union[:17],1))*100)
