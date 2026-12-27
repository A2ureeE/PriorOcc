"""Split a historical measurement between original, observed and future positions."""
import numpy as np
import torch
from tools.eval import allocation_v285 as move


def register(track,alignment,continued,shape=(200,200)):
    """Build one capacity-limited plan. The current-time footprint ignores continuation."""
    if (alignment.shape!=track.weight.shape or continued.shape!=alignment.shape or
            not np.isfinite(alignment).all() or not np.isfinite(continued).all() or
            (continued<0).any() or (alignment<=0).any() or (alignment>1).any()
            or (continued>alignment).any()):
        raise ValueError('Invalid probabilities of past and future movement')
    ratio = continued/alignment
    src,where,value = [],[],[]
    for mode,prob in [('split',ratio),('observed',1.-ratio)]:
        plan = move.prepare(track,mode,True,shape).routes
        slot = np.flatnonzero(plan.lookup.numpy()>=0)
        dest = slot[plan.dest.numpy()]
        ids = plan.row.numpy()
        scale = prob[ids]
        # Both histories arrive at exactly the same measured point at t=0.
        first = dest<shape[0]*shape[1]
        scale = np.where(first,float(mode=='split'),scale)
        valid = scale>0.
        src.append(ids[valid])
        where.append(dest[valid])
        value.append((scale[valid]*plan.value.numpy()[valid]).astype('f'))
    n = shape[0]*shape[1]
    exits = np.arange(5)[:,None]*n+track.site[None]
    row,dst,amount = (np.concatenate(v) for v in (src,where,value))
    union = np.unique(np.r_[exits.ravel(),dst])
    lookup = np.full(5*n,-1,np.int32)
    lookup[union] = np.arange(len(union),dtype=np.int32)
    arrays = (track.site.astype('i8'),row,lookup[dst].astype('i8'),amount,lookup[exits].astype('i8'),
              union%n,lookup.reshape(5,n))
    routes = move.Routes(shape,*(torch.from_numpy(v) for v in arrays))
    return move.Plan(routes,torch.from_numpy(alignment.astype('f')))
