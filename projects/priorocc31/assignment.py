"""A conditional labeling loss for pairs sharing a camera-derived prior."""
from typing import NamedTuple
import numpy as np
import torch
from torch.nn import functional as F
from . import sampling, paired, sequence, camera

MAX_PAIRS = 2048
MODES = ('individual','local','shuffle','image','shift')


class Clip(NamedTuple):
    index: int
    inputs: sequence.Frame
    ix: torch.Tensor
    labels: torch.Tensor
    shuffle: torch.Tensor
    active: torch.Tensor


def pairs(labels,mask,seed):
    rng = np.random.default_rng(seed)
    pop = sampling.population(labels,mask)
    cells,_ = paired.units(pop)
    n = min(len(cells),MAX_PAIRS)
    if n==0:
        raise ValueError('Need a visible boundary')
    if n<len(cells):
        cells = cells[rng.choice(len(cells),size=n,replace=False)]
    indices = np.zeros((MAX_PAIRS,2),dtype='i8')
    categories = np.zeros_like(indices)
    indices[:n],categories[:n] = pop.ids[cells],pop.label[cells]
    np.testing.assert_array_equal(sampling.parent(indices[:n,0]),sampling.parent(indices[:n,1]))
    if np.any(categories[:n,0]>=categories[:n,1]):
        raise ValueError('Expected ordered unlike labels')
    # Permute second sites only among otherwise identical label pairs. For a
    # singleton there is no legal negative and its original pair is preserved.
    keys = categories[:n,0]*18+categories[:n,1]
    other = np.arange(MAX_PAIRS)
    order = np.argsort(keys,kind='stable')
    for rows in np.split(order,np.flatnonzero(np.diff(keys[order]))+1):
        if len(rows)>1:
            random = rng.permutation(rows)
            other[random] = np.roll(random,1)
    np.testing.assert_array_equal(categories,categories[other])
    return tuple(torch.from_numpy(v) for v in (indices,categories,other,np.arange(MAX_PAIRS)<n))


class Dataset(sequence.Clips):
    def __getitem__(self,key):
        epoch,index = key
        if epoch<0 or not 0<=index<len(self):
            raise IndexError(key)
        j = self.data.anchors[index]
        frame = sequence.Frame(*(v[None] for v in self.data.current(j)))
        seed = np.random.SeedSequence([334,self.seed,epoch,j])
        return Clip(j,frame,*pairs(*self.data.read(j),seed))


def shifted(module,inputs):
    # Only the first 256 entries come from the image. The last three entries
    # are the direction and must remain attached to the physical ray.
    value, = inputs
    image = value[:,:256].reshape(-1,16,44,256).roll(22,2).reshape(-1,256)
    return (torch.cat([image,value[:,256:]],1),)


def scores(raw,ix,labels):
    b = torch.arange(len(raw),device=raw.device)[:,None,None]
    value = raw.view(len(raw),-1,18)[b,ix].float()
    key = labels[:,:,None,:].expand(-1,-1,2,-1)
    two = value.gather(3,key)
    return two[:,:,0,0]-two[:,:,0,1],two[:,:,1,1]-two[:,:,1,0]


def conditional(left,right,mode,shuffle):
    if mode=='individual':
        return .5*(F.softplus(-left)+F.softplus(-right))
    if mode=='shuffle':
        right = right.gather(1,shuffle)
    return F.softplus(-left-right)


def evidence(net,hint,ix,labels):
    b = torch.arange(len(hint),device=hint.device)[:,None]
    pos = camera.compact(ix[:,:,0])
    support = hint[b,pos].half().float()
    field = net.observation(support.new_zeros((*support.shape[:-1],18)),support)
    logp = field.log().gather(2,labels)
    return (logp[:,:,0]-logp[:,:,1]).abs()


def spatial(net,allowed):
    for name,parameter in net.named_parameters():
        parameter.requires_grad_(allowed(name))
    return net
