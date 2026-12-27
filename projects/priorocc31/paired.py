"""Paired training sites that share the same projected semantic evidence.

Every eligible slot belongs to exactly one draw unit, either a different-label
pair in one parent cell or an individual. Uniform draws inside strata and the
inverse selection probability preserve even the rarest labels' total weights.
"""
import numpy as np
from . import sampling as base


def units(p):
    # Sort by cell then label. Pair halves of the sorted list, ignoring the
    # middle entry at odd counts. This attains the maximal number of unlike pairs.
    live = np.flatnonzero(p.border)
    if not len(live):
        return np.empty((0,2),dtype=np.int64),np.arange(len(p.ids))
    order = live[np.argsort(p.cell[live]*18+p.label[live],kind='stable')]
    cell = p.cell[order]
    start = np.flatnonzero(np.r_[True,cell[1:]!=cell[:-1]])
    lengths = np.diff(np.r_[start,len(order)])
    pos = np.arange(len(order))-np.repeat(start,lengths)
    width = np.repeat(lengths,lengths)
    left = np.flatnonzero(pos<width//2)
    pair = np.stack((order[left],order[left+(width[left]+1)//2]),1)
    pair = pair[p.label[pair[:,0]]!=p.label[pair[:,1]]]
    single = np.ones(len(p.ids),dtype=bool)
    single[pair] = False
    return pair,np.flatnonzero(single)


def draw(index,key,size,rng):
    if not size and not len(index):
        return np.empty(0,dtype=np.int64),np.empty(0)
    count = np.bincount(key)
    totals = count[count>0]
    num = base.allocate(totals,size)
    order = np.argsort(key,kind='stable')
    bins = np.split(order,np.cumsum(totals)[:-1])
    selected = np.concatenate([ids[rng.choice(len(ids),m,replace=False)] for ids,m in zip(bins,num)])
    return index[selected].reshape(-1),np.repeat(totals/num,num*index.shape[1])


def select(p,size,rng):
    pairs,single = units(p)
    keys = p.label[pairs[:,0]]*18+p.label[pairs[:,1]]
    solo = p.label[single]
    left = max(len(np.unique(keys)),(size-len(single)+1)//2)
    right = min(len(pairs),(size-len(np.unique(solo)))//2)
    if left>right or (not len(single) and size%2):
        # Very small artificial populations may not allow exact pair sampling.
        return base.select(p,size,rng,'conflict')
    # Split the budget evenly between paired and isolated evidence if possible.
    n = min(max(size//4,left),right)
    pair,wp = draw(pairs,keys,n,rng)
    rest,wr = draw(single[:,None],solo,size-2*n,rng)
    return np.r_[pair,rest],np.r_[wp,wr]*size/len(p.ids)
