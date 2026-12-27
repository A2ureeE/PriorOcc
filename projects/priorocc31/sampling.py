"""Fixed-budget training strata from visible categories and shared evidence cells.

There are no inference-time inputs or priors here. Positions are native XYZ
indices. Inverse draw probabilities preserve each stratum's contribution.
"""
from typing import NamedTuple
import numpy as np

MODES = ('uniform','category','conflict')
NATIVE = 200*200*16
FREE = 17


def parent(idx):
    return (idx//6400)*800 + ((idx//16)%200//2)*8 + idx%16//2


class Population(NamedTuple):
    ids: np.ndarray
    label: np.ndarray
    cell: np.ndarray
    border: np.ndarray


def population(labels,mask):
    if (labels.size!=NATIVE or labels.shape!=mask.shape or mask.dtype!=np.bool_
            or labels.dtype.kind not in 'iu'):
        raise ValueError('Expected one XYZ label and a visibility bit per native cell')
    idx = np.flatnonzero((mask&(labels>=0)&(labels<=FREE)).reshape(-1))
    y = labels.reshape(-1)[idx].astype(np.int64)
    cell = parent(idx)
    # All neighbors here are annotated. Ignore occluded layers.
    smallest = np.full(80000,FREE,dtype=np.int64)
    largest = np.full(80000,-1,dtype=np.int64)
    np.minimum.at(smallest,cell,y)
    np.maximum.at(largest,cell,np.where(y==FREE,-1,y))
    empty = np.bincount(cell[y==FREE],minlength=80000)>0
    mixed = (smallest<FREE)&empty
    other = (largest>smallest)
    border = np.where((y!=FREE)&other[cell],2,mixed[cell].astype(np.int64))
    return Population(idx,y,cell,border)


def allocate(n,size):
    """Capped largest remainder sampling with a minimum of one per nonempty stratum."""
    n = np.asarray(n)
    if n.ndim!=1 or n.dtype.kind not in 'iu' or not len(n) or (n<=0).any() or not len(n)<=size<=n.sum():
        raise ValueError('A draw must cover every observed group without replacement')
    mass = np.sqrt(n)
    take = np.zeros(len(n),dtype=np.int64)
    # Distribute proportional shares until all remaining groups can accept their quota.
    while take.sum()<size:
        room = n-take
        demand = mass*(room>0)
        target = demand*((size-take.sum())/demand.sum())
        portion = np.minimum(room,np.floor(target).astype(np.int64))
        take += portion
        if np.any((target>=room)&(room>0)):
            continue
        remaining = int(size-take.sum())
        if remaining:
            residual = np.where(n>take,target-portion,-1.)
            take[np.argsort(-residual,kind='stable')[:remaining]] += 1
    # Very small classes in highly skewed bins can round to zero.
    for k in np.flatnonzero(take==0):
        largest = take.argmax()
        take[largest] -= 1
        take[k] = 1
    if take.sum()!=size or (take<=0).any() or (take>n).any():
        raise RuntimeError('Invalid allocation')
    return take


def select(p,size,rng,mode):
    if mode not in MODES or not 0<size<=len(p.ids):
        raise ValueError('Invalid position draw')
    if mode=='uniform':
        return rng.choice(len(p.ids),size,replace=False),np.ones(size)
    key = p.label if mode=='category' else 3*p.label+p.border
    counts = np.bincount(key)
    totals = counts[counts>0]
    chosen = allocate(totals,size)
    order = np.argsort(key,kind='stable')
    groups = np.split(order,np.cumsum(totals)[:-1])
    slots = np.concatenate([g[rng.choice(len(g),v,replace=False)] for g,v in zip(groups,chosen)])
    weight = np.repeat(totals/chosen,chosen)*size/len(p.ids)
    return slots,weight


def paired(p,idx):
    use = p.cell[idx]
    low = np.full(80000,FREE+1,dtype=np.int64)
    high = np.full(80000,-1,dtype=np.int64)
    np.minimum.at(low,use,p.label[idx])
    np.maximum.at(high,use,p.label[idx])
    return high[use]>low[use]
