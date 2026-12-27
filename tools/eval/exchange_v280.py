"""Move class evidence in a shared frame, keeping one normalized posterior.

For each moving source, construct its four future footprints in current
coordinates *before* reading any labels. Repeated destinations share an
arrival budget. Only the world-aligned current branch will see the update.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

MOBILE = (2,3,4,5,6,7,9,10)
MODES = ('both','arrive','leave','empty')


@dataclass
class Routes:
    shape: tuple
    source: torch.Tensor    # original xy index
    row: torch.Tensor       # index into source
    dest: torch.Tensor      # destination in the compact field
    value: torch.Tensor     # bilinear weight
    exits: torch.Tensor     # departure in the compact field, horizon x source
    sites: torch.Tensor     # original xy index for each modified position
    lookup: torch.Tensor    # horizon x nx*ny, -1 for unchanged positions

    def to(self,device):
        return Routes(self.shape,*(v.to(device) for k,v in vars(self).items() if k!='shape'))


class Update(NamedTuple):
    field: torch.Tensor
    lookup: torch.Tensor
    totals: torch.Tensor   # offered in grid, accepted, blocked, removed, outside, max mass error


def columns(flow):
    """Read a single velocity per column, still cells have no sparse rows."""
    if flow.ndim!=3 or flow.shape[-1]!=2 or not np.isfinite(flow).all():
        raise ValueError('Expected an XY velocity field')
    u,v = np.nonzero((flow!=0.).any(2))
    return np.stack((u,v),1),flow[u,v].astype(np.float64)


def prepare(flow,cell=.4,seconds=.5):
    """Split continuous translations over up to four adjacent pillars.

    Explicitly allow loss across the visible range. Never renormalize a
    partially visible kernel by its remaining fraction.
    """
    if not (cell>0 and seconds>0):
        raise ValueError('Nonpositive units')
    loc,velocity = columns(flow)
    nx,ny = flow.shape[:2]
    n = nx*ny
    begin = loc[:,0]*ny+loc[:,1]
    delta = velocity*(seconds/cell)
    time = np.arange(4)[:,None]
    xy = loc[None]+(time+1)[:,:,None]*delta[None]
    floor = np.floor(xy).astype(np.int64)
    offsets = np.array([[0,0],[0,1],[1,0],[1,1]])
    end = floor[:,:,None]+offsets
    value = (1.-np.abs(xy[:,:,None]-end)).prod(-1)
    mask = (value>0)&((end>=0)&(end<np.array([nx,ny]))).all(-1)
    k,r,b = np.nonzero(mask)
    i,j = end[k,r,b].T
    goal = k*n+i*ny+j
    exits = time*n+begin[None,:]
    union = np.unique(np.concatenate((exits.ravel(),goal)))
    lookup = np.full(n*4,-1,np.int32)
    lookup[union] = np.arange(len(union),dtype=np.int32)
    arrays = (begin,r,lookup[goal].astype(np.int64),value[k,r,b].astype('f'),
              lookup[exits].astype(np.int64),union%n,lookup.reshape(4,n))
    return Routes((nx,ny),*(torch.from_numpy(a) for a in arrays))


def redistribute(now,plan,mode='both'):
    if (mode not in MODES or now.ndim!=4 or now.shape[-1]!=18 or now.shape[:2]!=plan.shape
            or now.device!=plan.source.device or not now.is_floating_point()):
        raise ValueError('Unregistered observations or unknown treatment')
    shape = (-1,now.size(2),18)
    original = now.reshape(shape)
    if not plan.sites.numel():
        return Update(original[:0],plan.lookup,now.new_zeros(6,dtype=torch.float32))

    def read(ids):
        p = original.index_select(0,ids).float()
        return p/p.sum(2,keepdim=True).clamp_min(1.e-15)

    base = read(plan.sites)
    travel = read(plan.source)[:,:,MOBILE]
    remove = torch.zeros_like(base[:,:,MOBILE],memory_format=torch.contiguous_format)
    incoming = torch.zeros_like(remove)
    if mode!='arrive':
        # One departure per source per time, even when the footprint leaves.
        remove[plan.exits] = travel[None]
    if mode!='leave':
        value = travel.index_select(0,plan.row)*plan.value[:,None,None]
        incoming.index_add_(0,plan.dest,value)
    fixed = [17] if mode=='empty' else [k for k in range(18) if k not in MOBILE]
    terrain = base[:,:,fixed]
    available = terrain.sum(-1,keepdim=True)
    returned = remove.sum(-1,keepdim=True)
    capacity = available+returned
    offered = incoming.sum(-1,keepdim=True)
    accepted = torch.minimum(capacity,offered)
    credit = incoming*(accepted/offered.clamp_min(1.e-15))
    background = terrain/available.clamp_min(1.e-15)
    background[:,:,-1] += (available[:,:,0]==0.).float()
    final = base.clone()
    final[:,:,MOBILE] = base[:,:,MOBILE]-remove+credit
    final[:,:,fixed] = background*(capacity-accepted)
    lost = travel.sum()*4.-offered.sum() if mode!='leave' else travel.new_zeros(())
    stat = torch.stack((offered.sum(),accepted.sum(),(offered-accepted).sum(),returned.sum(),
                        lost,(final.sum(-1)-1.).abs().max()))
    return Update(final.to(now.dtype).contiguous(),plan.lookup,stat)


def dense(now,update):
    """Materialization for unit tests. Streaming only reads compact updates."""
    n = now.size(0)*now.size(1)
    result = now.reshape(1,n,now.size(2),18).expand(4,-1,-1,-1).clone()
    valid = update.lookup>=0
    result[valid] = update.field[update.lookup[valid].long()]
    return result.reshape(4,*now.shape)
