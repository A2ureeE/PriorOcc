"""Unordered class likelihood and relative placement for shared image evidence."""
from typing import NamedTuple
import numpy as np
import torch
from torch.nn import functional as F
from . import assignment, paired, sampling, sequence, camera

MODES = ('direct','mean','prior','remote','only')
COUNT = 4096


class Clip(NamedTuple):
    index: int
    inputs: sequence.Frame
    ids: torch.Tensor
    y: torch.Tensor
    weight: torch.Tensor
    other: torch.Tensor
    remote: torch.Tensor


def sites(labels,mask,seed,count=COUNT):
    rng = np.random.default_rng(seed)
    p = sampling.population(labels,mask)
    pair,single = paired.units(p)
    n = min(len(pair),count//4)
    codes = p.label[pair[:,0]]*18+p.label[pair[:,1]]
    left,a = paired.draw(pair,codes,n,rng)
    right,b = paired.draw(single[:,None],p.label[single],count-2*n,rng)
    rows = np.r_[left,right]
    ids,y = p.ids[rows],p.label[rows]
    weight = np.r_[a,b]*(count/len(p.ids))
    np.testing.assert_allclose(np.bincount(y,weights=weight,minlength=18),
                               np.bincount(p.label,minlength=18)*(count/len(p.ids)),atol=1.e-6,rtol=1.e-8)
    other = np.arange(count)
    other[:2*n] ^= 1
    np.testing.assert_array_equal(sampling.parent(ids[other]),sampling.parent(ids))
    remote = other.copy()
    if n:
        classes = y[:2*n:2]*18+y[1:2*n:2]
        for c in np.unique(classes):
            z = 2*rng.permutation(np.flatnonzero(classes==c))
            w = np.roll(z,1)+1
            remote[z],remote[w] = w,z
        np.testing.assert_array_equal(y[other],y[remote])
        np.testing.assert_array_equal(remote[remote],np.arange(count))
        np.testing.assert_array_equal(weight,weight[remote])
    return tuple(torch.from_numpy(v) for v in (ids,y,weight.astype('f'),other,remote))


class Dataset(sequence.Clips):
    def __getitem__(self,key):
        epoch,index = key
        if epoch<0 or not 0<=index<len(self):
            raise IndexError(key)
        j = self.data.anchors[index]
        f = sequence.Frame(*(v[None] for v in self.data.current(j)))
        seed = np.random.SeedSequence([337,self.seed,epoch,j])
        return Clip(j,f,*sites(*self.data.read(j),seed))


def exchange(tensor,partner):
    if tensor.ndim==2:
        return tensor.gather(1,partner)
    return tensor.gather(1,partner[:,:,None].expand_as(tensor))


def assignment_loss(z,y,partner):
    correct = z.gather(2,y[:,:,None]).squeeze(-1)
    other = z.gather(2,exchange(y,partner)[:,:,None]).squeeze(-1)
    difference = correct-other
    return .5*F.softplus(-difference-exchange(difference,partner))*(y!=exchange(y,partner))


def decompose(z,bonus,y,other,remote,mode):
    if mode not in MODES:
        raise ValueError('Unknown gradient path')
    paired_mask = (y!=exchange(y,other))[:,:,None]
    source = z
    if mode=='mean':
        core = z-z.detach()
        source = z.detach()+.5*(core+exchange(core,other))
    elif mode=='prior':
        source = torch.where(paired_mask,z.detach(),z)
    elif mode=='only':
        source = z.detach()
    logp = (source+bonus).log_softmax(-1)
    true = logp.gather(2,y[:,:,None]).squeeze(-1)
    # Sum both members. Each subtracts half the conditional loss.
    content = -true-assignment_loss(source,y,other)
    location = assignment_loss(z,y,remote if mode=='remote' else other)
    return content,location


def predict(net,raw,hints,ids):
    b = torch.arange(len(raw),device=raw.device)[:,None]
    spatial = raw.view(len(raw),-1,18)[b,ids].float()
    prompt = hints[b,camera.compact(ids)].half()
    # Observation(0,q) = softmax(e). Adding log softmax(e) differs from
    # adding e only by a common constant that cancels across the 18 labels.
    bonus = net.observation(torch.zeros_like(spatial),prompt).log()
    return spatial,bonus
