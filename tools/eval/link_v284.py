"""Streaming counterpart of the raw three-frame velocity estimate.

The scorer never needs a full occupancy map on the CPU. A column carries
one leading actor category, eight peak probabilities and a height profile.
No RGB descriptors or class-corrected evidence enter motion estimation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label

from tools.eval import pair_v279 as pair, exchange_v280 as ex


def reference(packet):
    """Slow packer used in the independent equivalence test."""
    index = pair.cache.CUES.index('raw')
    classes = packet['labels'][index]
    scores = packet['peak'][index]
    heights = packet['height'][index]
    visible = np.stack([(classes==c).any(-1) for c in ex.MOBILE],-1)
    code = np.where(visible.any(-1),np.where(visible,scores,0.).argmax(-1)+1,0)
    return np.concatenate((code[:,:,None].astype(np.float16),scores,heights),2)


def regions(packet):
    if packet.shape!=(200,200,25) or packet.dtype!=np.float16:
        raise ValueError('Expect 25 values per column')
    lead = packet[:,:,0].astype(np.int32)
    image = packet[:,:,1:9].astype('f')
    coords = np.argwhere(lead>0)
    i,j = coords.T
    owner = np.full((200,200),-1,np.int32)
    codes = []
    for c in np.unique(lead[i,j]):
        mask = lead==c
        ids,n = label(mask,structure=np.ones((3,3)))
        owner[mask] = ids[mask]+(len(codes)-1)
        codes.extend([int(c)-1]*n)
    group = owner[i,j]
    cls = np.asarray(codes,dtype=np.int64)
    xy = (coords-99.5)*pair.CELL
    heights = packet[i,j,9:].astype(float)
    size = heights.sum(1)
    total = np.bincount(group,weights=size,minlength=len(codes))
    share = size/total[group]
    def mean(v):
        out = np.zeros((len(codes),v.shape[1]))
        np.add.at(out,group,share[:,None]*v)
        return out
    center = mean(xy)
    local = xy-center[group]
    cov = mean((local[:,:,None]*local[:,None,:]).reshape(len(i),4)).reshape(len(codes),2,2)
    cov += np.eye(2)[None]*pair.CELL**2/12.
    post = np.sqrt(pair.weights(mean(image[i,j])))
    profile = np.sqrt(pair.weights(mean(heights)))
    return pair.Parts(owner,center,cov,total,post,cls,profile,None,None,image,xy,group,share)


@dataclass
class History:
    prior: object = None
    edge: object = None

    def clear(self):
        self.prior,self.edge = None,None

    def consume(self,packet,prev2cur,gaps):
        if len(gaps)!=2 or min(gaps)<0. or (gaps[-1]==0. and gaps[0]!=0.):
            raise ValueError('Invalid history')
        if gaps[-1]==0.:
            self.clear()
        if (self.prior is None)!=(gaps[-1]==0.) or (self.edge is None)!=(gaps[0]==0.):
            raise ValueError('Missing observed history')
        here = regions(packet)
        link = speed = None
        if self.prior is not None:
            pose = pair.cache.t.fp.tr.fc.planar(prev2cur[1])
            link = pair.connect(pair.edges(here,self.prior,pose,float(gaps[1])))
            if self.edge is not None:
                velocity = pair.continuous(link,self.edge,pose).astype('f')
                speed = np.pad(velocity,((0,1),(0,0)))[here.owner]
        self.prior,self.edge = here,link
        return speed
