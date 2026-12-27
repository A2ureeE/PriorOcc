"""Split static and moving explanations before spatial interpolation.

The same motion has two starting frames. The last observation has four
future maps, while the earlier observation also has a map for the present.
"""
from typing import NamedTuple
import numpy as np
import torch

from tools.eval.exchange_v280 import MOBILE, Routes, Update


class Plan(NamedTuple):
    routes: Routes
    fraction: torch.Tensor

    def to(self,device):
        return Plan(self.routes.to(device),self.fraction.to(device))


def prepare(track,mode,past=False,shape=(200,200),cell=.4,seconds=.5):
    """'contract' is the earlier method. 'split' leaves 1-r stationary."""
    if (mode not in ('contract','back','align','split','observed') or not (cell>0 and seconds>0)
            or (not past and mode in ('back','align','observed'))):
        raise ValueError('Unknown mode or scale')
    src,offset,velocity,r = track
    nx,ny = shape
    n = nx*ny
    count = 5 if past else 4
    if (src.shape!=(len(src),) or src.dtype.kind!='i' or (src<0).any() or (src>=n).any()
            or len(np.unique(src))!=len(src) or offset.shape!=velocity.shape
            or offset.shape!=(len(src),2) or r.shape!=src.shape
            or not all(np.isfinite(a).all() for a in track)
            or (r<=0.).any() or (r>1.).any() or (not past and offset.any())):
        raise ValueError('Expected unique supported sites and valid probabilities')
    xy = np.stack((src//ny,src%ny),1)
    if mode in ('contract','back'):
        velocity = (velocity*r[:,None]).astype('f').astype(float)
    if mode in ('observed','align'):
        velocity = np.zeros_like(velocity)
    if mode=='back':
        velocity,offset = -velocity,-offset
    fraction = r if mode in ('split','align') else np.ones_like(r)
    t = np.arange(count)[:,None]
    end = xy[None]+(offset/cell)[None]+(t+int(not past))[:,:,None]*(velocity*(seconds/cell))[None]
    tile = np.floor(end).astype(np.int64)[:,:,None]+np.array([[0,0],[0,1],[1,0],[1,1]])
    weight = (1.-np.abs(end[:,:,None]-tile)).prod(-1)
    valid = (weight>0)&((tile>=0)&(tile<np.asarray(shape))).all(-1)
    k,i,b = np.nonzero(valid)
    x,y = tile[k,i,b].T
    target = k*n+x*ny+y
    exits = t*n+src[None]
    union = np.unique(np.concatenate((exits.ravel(),target)))
    lookup = np.full(n*count,-1,np.int32)
    lookup[union] = np.arange(len(union),dtype=np.int32)
    arrays = (src.astype('i8'),i,lookup[target].astype('i8'),weight[k,i,b].astype('f'),
              lookup[exits].astype('i8'),union%n,lookup.reshape(count,n))
    return Plan(Routes(shape,*(torch.from_numpy(a) for a in arrays)),torch.from_numpy(fraction.astype('f')))


def blank(now,past=False):
    nx,ny,nz,c = now.shape
    return Update(now.reshape(-1,nz,c)[:0],
                  now.new_full((5 if past else 4,nx*ny),-1,dtype=torch.int32),
                  now.new_zeros(6,dtype=torch.float32))


def transfer(now,plan):
    route,fraction = plan
    if (now.ndim!=4 or now.shape[-1]!=18 or now.shape[:2]!=route.shape or not now.is_floating_point()
            or route.source.device!=now.device or fraction.device!=now.device
            or fraction.shape!=route.source.shape or len(route.lookup) not in (4,5)):
        raise ValueError('Mismatched sources')
    if not len(route.source):
        return blank(now,len(route.lookup)==5)
    original = now.reshape(-1,now.size(2),18)
    def read(ids):
        p = original.index_select(0,ids).float()
        return p/p.sum(2,keepdim=True).clamp_min(1.e-15)
    base = read(route.sites)
    travel = read(route.source)[:,:,MOBILE]*fraction[:,None,None]
    remove = base.new_zeros((len(route.sites),now.size(2),len(MOBILE)))
    incoming = torch.zeros_like(remove)
    remove[route.exits] = travel[None]
    incoming.index_add_(0,route.dest,travel.index_select(0,route.row)*route.value[:,None,None])
    fixed = [j for j in range(18) if j not in MOBILE]
    background = base[:,:,fixed]
    available = background.sum(-1,keepdim=True)
    released = remove.sum(-1,keepdim=True)
    capacity = available+released
    offered = incoming.sum(-1,keepdim=True)
    accepted = torch.minimum(capacity,offered)
    ratio = background/available.clamp_min(1.e-15)
    ratio[:,:,-1] += (available[:,:,0]==0.).float()
    final = base.clone()
    final[:,:,MOBILE] = base[:,:,MOBILE]-remove+incoming*(accepted/offered.clamp_min(1.e-15))
    final[:,:,fixed] = ratio*(capacity-accepted)
    outside = travel.sum()*len(route.lookup)-offered.sum()
    stat = torch.stack((offered.sum(),accepted.sum(),(offered-accepted).sum(),released.sum(),outside,
                        (final.sum(-1)-1.).abs().max()))
    return Update(final.to(now.dtype).contiguous(),route.lookup,stat)
