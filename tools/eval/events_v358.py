"""Offline voxel transitions for existing causal forecasts, never a prediction input."""
import numpy as np


def pair(start,visible,end,mask,transform):
    """Return target indices and aligned source labels. Code 18 means not observed."""
    if (start.shape!=(200,200,16) or visible.shape!=start.shape or end.shape!=start.shape or
            mask.shape!=start.shape or transform.shape!=(4,4) or not np.isfinite(transform).all()):
        raise ValueError('Expected two registered occupancy grids and a finite rigid transform')
    ids = np.flatnonzero((mask&(end<18)).reshape(-1))
    # Future ego voxel centers transformed into the observation ego frame.
    scale = np.array([-40.,-40.,-1.])
    xyz = np.stack([ids//3200,ids//16%200,ids%16],1)
    point = scale+.4*(xyz+.5)
    inv = np.linalg.inv(transform)
    index = np.floor((point@inv[:3,:3].T+inv[:3,3]-scale)/.4).astype('i4')
    i,j,k = index.T
    inside = (i>=0)&(i<200)&(j>=0)&(j<200)&(k>=0)&(k<16)
    old = np.full(len(ids),18,dtype='u1')
    at = (i[inside]*200+j[inside])*16+k[inside]
    old[inside] = np.where(visible.reshape(-1)[at],start.reshape(-1)[at],18)
    return ids,old.astype('i4')*18+end.reshape(-1)[ids]


def histogram(ids,truth,pred):
    if pred.shape!=(200,200,16) or pred.dtype!=np.uint8 or truth.shape!=ids.shape:
        raise ValueError('One prediction for every target')
    return np.bincount(18*truth+pred.reshape(-1)[ids],minlength=19*18*18).reshape(19,18,18)


def totals(cube,category):
    """Rows are source, target and forecast. Both endpoints must be visible."""
    if cube.shape!=(19,18,18) or not 0<=category<17:
        raise ValueError('Invalid event counts')
    all_known = cube[:18]
    c = category
    arrivals = all_known[:,c].sum(0)-cube[c,c]
    exits = all_known[c].copy()
    exits[c] = 0
    kept = cube[c,c]
    unseen = cube[18,c]
    return dict(enter=arrivals.sum(),hit=arrivals[c],keep=kept.sum(),stay=kept[c],
                leave=exits.sum(),ghost=exits[:,c].sum(),restored=np.trace(exits),
                road=exits[[11,13]].sum(),surface=exits[11,11]+exits[13,13],
                clear=exits[17].sum(),free=exits[17,17],unknown=unseen.sum(),found=unseen[c])
