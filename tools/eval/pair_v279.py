"""Temporal correspondence of calibrated actor support, with a stationary option.

Only past/current predictions and observed ego-motion enter the algorithm.
A pair must explain both its newly occupied and abandoned locations. A
second interval checks consistency on small regions and at noisy boundaries.
"""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from scipy.ndimage import label, map_coordinates
from scipy.spatial.distance import cdist
from tools.eval import observe_v279 as cache

ACTORS = np.asarray(cache.MOBILE)
CELL = .4
RANGE = 31.2  # Existing common physical envelope in metres per second.


def unit(a):
    return a/np.linalg.norm(a,axis=1,keepdims=True).clip(min=1.e-15)


def weights(a):
    return a/a.sum(axis=1,keepdims=True).clip(min=1.e-15)


@dataclass
class Parts:
    owner: np.ndarray
    centres: np.ndarray
    shape: np.ndarray
    size: np.ndarray
    category: np.ndarray
    label: np.ndarray
    profile: np.ndarray
    color: np.ndarray
    context: np.ndarray
    image: np.ndarray
    xy: np.ndarray
    elements: np.ndarray
    share: np.ndarray

    def mean(self,x):
        if len(x)!=len(self.xy):
            raise ValueError('Need values for every supported position')
        return np.bincount(self.elements,weights=self.share*x,minlength=len(self.size))


def regions(data,mode):
    if mode not in cache.CUES:
        raise ValueError('Unknown observations')
    idx = cache.CUES.index(mode)
    hard = data['labels'][idx]
    probs = data['peak'][idx].astype('f')
    if hard.shape!=(200,200,16) or probs.shape!=(200,200,8):
        raise ValueError('Mismatched spatial model')
    allowed = np.stack([(hard==c).any(2) for c in ACTORS],axis=2)
    category = np.where(allowed,probs,0.).argmax(2)
    marked = allowed.any(2)
    parts = np.full((200,200),-1,np.int32)
    codes = []
    for c in range(len(ACTORS)):
        valid = marked&(category==c)
        groups,total = label(valid,structure=np.ones((3,3)))
        parts[valid] = groups[valid]-1+len(codes)
        codes.extend([c]*total)
    i,j = np.nonzero(marked)
    group = parts[i,j]
    cls = np.asarray(codes,dtype=np.int64)
    n = len(cls)
    pixels = np.stack((i,j),1)
    xy = (pixels-99.5)*CELL
    height = data['height'][idx,i,j].astype(float)
    size = height.sum(1)
    if (size<=0.).any():
        raise ValueError('Actor has no spatial support')
    total = np.bincount(group,weights=size,minlength=n)
    share = size/total[group]

    def mean(a):
        y = np.zeros((n,a.shape[1]))
        np.add.at(y,group,a*share[:,None])
        return y

    center = mean(xy)
    local = xy-center[group]
    cov = mean((local[:,:,None]*local[:,None,:]).reshape(len(i),4)).reshape(n,2,2)
    # Account for the finite footprint of a cell in a singleton region.
    cov += np.eye(2)[None]*CELL**2/12.
    posterior = np.sqrt(weights(mean(probs[i,j])))
    appearance = unit(mean(data['rgb'][i//2,j//2].astype(float)))
    prior = data['prior'][int(mode=='shift'),i//2,j//2].astype(float)
    hint = np.sqrt(weights(mean(prior)))
    return Parts(parts,center,cov,total,posterior,cls,np.sqrt(weights(mean(height))),
                 appearance,hint,probs,xy,group,share)


def rigid(points,mat):
    return points@mat[:2,:2].T+mat[:2,2]


def changes(current,previous,pose):
    """Signed support relative to the same stationary positions in the other frame."""
    old = (current.xy-pose[:2,2])@pose[:2,:2]
    prev_xy = old/CELL+99.5
    labels = current.label[current.elements]
    idx = np.rint(current.xy/CELL+99.5).astype(np.int64)
    a = current.image[idx[:,0],idx[:,1],labels]
    b = map_coordinates(previous.image,np.column_stack((prev_xy,labels)).T,order=1,
                        mode='constant',cval=np.nan,prefilter=False)
    a,b = current.mean(np.where(np.isfinite(b),a,0.)),current.mean(np.where(np.isfinite(b),b,0.))
    return (a-b)/(a+b).clip(min=1.e-12)


def shape_similarity(a,b):
    """Bhattacharyya coefficient for centred 2-D Gaussian footprints."""
    mix = .5*(a[:,None]+b[None])
    det = np.linalg.det(mix).clip(min=1.e-15)
    product = np.linalg.det(a)[:,None]*np.linalg.det(b)[None]
    return (product.clip(min=0.)**.25/np.sqrt(det)).clip(0.,1.)


class Pair(NamedTuple):
    velocity: np.ndarray
    weight: np.ndarray
    rise: np.ndarray
    fall: np.ndarray
    mass: np.ndarray
    distance: np.ndarray


def edges(a,b,pose,dt,appearance=False,semantic=False,strict=False):
    if pose.shape!=(3,3) or not .1<dt<2. or not np.allclose(pose[2],[0.,0.,1.]):
        raise ValueError('Need a past-to-present planar registration')
    old = rigid(b.centres,pose)
    distance = cdist(a.centres,old)
    speed = (a.centres[:,None]-old[None])/dt
    area = np.sqrt(a.size[:,None]*b.size[None])
    overlap = 2.*area/(a.size[:,None]+b.size[None])
    previous = pose[:2,:2]@b.shape@pose[:2,:2].T
    shape = shape_similarity(a.shape,previous)
    same = a.label[:,None]==b.label[None]
    identity = a.category@b.category.T
    if strict:
        identity = identity*same
    energy = shape*overlap*(a.profile@b.profile.T)*identity
    if appearance:
        energy *= (1.+a.color@b.color.T).clip(0.,2.)*.5
    if semantic:
        # Neutral if neither endpoint is observed in the sparse ray field.
        shared = (a.context.sum(1)[:,None]>0)&(b.context.sum(1)[None]>0)
        energy *= np.where(shared,a.context@b.context.T,1.)
    energy *= (1.-distance/(dt*RANGE)).clip(min=0.)
    return Pair(speed,energy,changes(a,b,pose),changes(b,a,np.linalg.inv(pose)),area,distance)


def reciprocal(q):
    if not q.size:
        return np.empty(0,int),np.empty(0,int)
    i = np.arange(len(q))
    j = q.argmax(1)
    selected = (i==q.argmax(0)[j]) & (q[i,j]>0.)
    return i[selected],j[selected]


def connect(pair,check=True):
    n = len(pair.rise)
    velocity = np.zeros((n,2))
    index = np.full(n,-1,int)
    i,j = reciprocal(pair.weight)
    if check:
        valid = (pair.rise[i]>0.)&(pair.fall[j]>0.)
        i,j = i[valid],j[valid]
    velocity[i] = pair.velocity[i,j]
    index[i] = j
    return velocity,index


def continuous(now,then,pose,strict=False):
    """Require one common motion explanation for both observed gaps.

    Reliability is scale free. Opposite vectors get zero mass. The
    squared distance of two vectors equals their summed squared lengths
    when their dot product is zero.
    """
    cur,idx = now
    old = np.pad(then[0],((0,1),(0,0)))[idx]@pose[:2,:2].T
    reliability = (2.*(cur*old).sum(1)/
                   ((cur*cur).sum(1)+(old*old).sum(1)).clip(min=1.e-16)).clip(0.,1.)
    if strict:
        return ((cur+old)*.5)*(reliability>.5)[:,None]
    return ((cur+old)*.5)*reliability[:,None]


def recover(pair,lag,pose,soft=False):
    """Compare *all* consecutive pairs before locking in any match.

    A candidate at each end of a three-frame trajectory must win the
    same path. Select one proposed path per middle support only.
    """
    n,m = pair.weight.shape
    out = np.zeros((n,2))
    if m!=len(lag.weight):
        raise ValueError('Different middle frame')
    if not pair.weight.size or not lag.weight.size:
        return out
    choices = []
    for j in range(m):
        first = np.flatnonzero((pair.weight[:,j]>0.)&(pair.rise>0.))
        last = np.flatnonzero((lag.weight[j]>0.)&(lag.fall>0.))
        if not len(first) or not len(last):
            continue
        a = pair.velocity[first,j]
        b = lag.velocity[j,last]@pose[:2,:2].T
        coherence = ((2.*a@b.T)/((a*a).sum(1)[:,None]+(b*b).sum(1)[None]).clip(min=1.e-12)).clip(0.,1.)
        strength = pair.weight[first,j,None]*lag.weight[j,last][None]*coherence
        u,v = np.unravel_index(strength.argmax(),strength.shape)
        if strength[u,v]>0.:
            choices.append((strength[u,v],first[u],last[v],.5*(a[u]+b[v]),coherence[u,v]))
    seen,used = set(),set()
    for _,i,k,velocity,score in sorted(choices,key=lambda item:-item[0]):
        if i not in seen and k not in used:
            out[i] = velocity*(score if soft else 1.)
            seen.add(i)
            used.add(k)
    return out
