"""Causal two-frame region proposals and optional independent horizon gates.

Input positions are selected only by the camera student. The head has no
access to scene names, masks, targets, attribute tags or absolute XYZ.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

from tools.eval import change_v174 as change
from tools.eval import shape_v174 as shape


FIELDS = ('log_mass','density','mass_balance','log_shift','log_deformation','similarity',
          'peak_now','peak_previous','arrival_departure','reverse_margin','ego_shift','ego_turn')
ARMS = ('short','geometry','value','protect')


class Proposal(NamedTuple):
    xy: np.ndarray
    group: np.ndarray
    velocity: np.ndarray
    permit: np.ndarray
    safe: np.ndarray
    features: np.ndarray


class Batch(NamedTuple):
    xy: np.ndarray
    group: np.ndarray
    velocity: np.ndarray
    weight: np.ndarray
    features: np.ndarray


@dataclass
class Linear:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    intercept: float

    def predict(self,x):
        return ((x-self.center)/self.scale)@self.weight+self.intercept>0.

    def data(self):
        return dict(center=self.center.tolist(),scale=self.scale.tolist(),
                    weight=self.weight.tolist(),intercept=float(self.intercept),fields=list(FIELDS))

    @classmethod
    def from_data(cls,item):
        vectors = [np.asarray(item[k],dtype=float) for k in ('center','scale','weight')]
        if (item['fields']!=list(FIELDS) or any(q.shape!=(len(FIELDS),) or
            not np.isfinite(q).all() for q in vectors) or np.any(vectors[1]<=0.)
            or not np.isfinite(item['intercept'])):
            raise ValueError('Invalid gate record')
        return cls(*vectors,float(item['intercept']))


def fit(x,utility,harm,protect):
    """Signed, utility-weighted ridge fit. Standardize on fitting inputs only."""
    x,utility,harm = np.asarray(x,float),np.asarray(utility,float),np.asarray(harm,bool)
    n = len(FIELDS)
    if (x.shape!=(len(utility),n) or harm.shape!=utility.shape or utility.ndim!=1
        or not np.isfinite(x).all() or not np.isfinite(utility).all()):
        raise ValueError('Invalid training set')
    guard = harm & protect
    weights = np.where(guard,np.maximum(1.,abs(utility)),abs(utility))
    signed = np.where(guard,-1.,np.sign(utility))
    active = weights>0
    if not active.any():
        return Linear(np.zeros(n),np.ones(n),np.zeros(n),-1.)
    x,w,y = x[active],weights[active],signed[active]
    center = x.mean(0)
    scale = x.std(0)
    scale[scale<1.e-6] = 1.
    a = np.column_stack([(x-center)/scale,np.ones(len(x))])
    w = w/w.mean()
    gram = a.T@(w[:,None]*a)+np.diag(np.r_[np.ones(n),0.])
    coefficients = np.linalg.solve(gram,a.T@(w*y))
    return Linear(center,scale,coefficients[:-1],float(coefficients[-1]))


def coordinates(part):
    return np.rint(part.xy/.4+99.5).astype(np.int64)


def peak_score(part,peak):
    return np.bincount(part.group,weights=peak[tuple(coordinates(part).T)]*part.weight,
                       minlength=part.count)


def propose(current,prior,pose,dt):
    """Preserve v174 matching. Other features can only veto a proposed move."""
    part,peak = current
    n = part.count
    xy = coordinates(part)
    blank = np.zeros(n,dtype=bool)
    empty = Proposal(xy,part.group,np.zeros((n,2)),blank,blank,np.zeros((n,len(FIELDS))))
    if (prior is None or not n or not prior[0].count or not .1<dt<1.
        or np.shape(pose)!=(3,3) or not np.isfinite(pose).all()):
        return empty
    old,earlier = prior
    here,a = shape.profiles(part,np.eye(3))
    then,b = shape.profiles(old,pose)
    v = shape.match(part,old,(here,a),pose,dt)[0]
    match = cdist(here-v*dt,then).argmin(1)
    paths = np.stack([v,-v],axis=1)
    margins = change.score(part,paths,peak.astype('f'),earlier.astype('f'),pose,dt)
    permit = (margins[:,0]>0.) & np.any(v!=0.,axis=1)
    motion = np.linalg.norm(v,axis=1)*dt/.4
    deformation = np.abs(a-b[match]).mean(1)/.4
    safe = permit & (motion>1.+deformation+1.e-9)
    m,n0 = part.size,old.size[match]
    counts = np.bincount(part.group,minlength=n)
    similarity = np.sum(part.image*old.image[match],axis=1)
    yaw = abs(np.arctan2(pose[1,0],pose[0,0]))
    x = np.column_stack([
        np.log1p(m),m/counts,np.minimum(m,n0)/np.maximum(m,n0),
        np.log1p(motion),np.log1p(deformation),np.clip(similarity,-1,1),
        peak_score(part,peak),peak_score(old,earlier)[match],margins[:,0],margins[:,1],
        np.full(n,np.linalg.norm(pose[:2,2])/.4),np.linalg.norm(here,axis=1)*yaw/.4])
    if x.shape!=(n,len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError('Invalid proposal feature')
    x[~permit] = 0.
    return Proposal(xy,part.group,np.where(permit[:,None],v,0.),permit,safe,x)


def acceptance(part,mode,models=None):
    if mode=='short':
        return np.repeat(part.permit[:,None],2,axis=1)
    if mode=='geometry':
        return np.repeat(part.safe[:,None],2,axis=1)
    if mode not in ('value','protect') or models is None or len(models)!=2:
        raise ValueError('Expected two fitted horizon models')
    return part.permit[:,None] & np.column_stack([m.predict(part.features) for m in models])


def bundle(items,mode,models=None):
    """Flatten a batch. Group indices index the whole batch, never other streams."""
    if not items:
        raise ValueError('Empty batch')
    offset = np.cumsum([0]+[len(p.permit) for p in items[:-1]])
    return Batch(
        np.concatenate([np.column_stack([np.full(len(p.xy),j,dtype=np.int64),p.xy])
                        for j,p in enumerate(items)]),
        np.concatenate([p.group.astype(np.int64)+i for p,i in zip(items,offset)]),
        np.concatenate([p.velocity for p in items]),
        np.concatenate([acceptance(p,mode,models) for p in items]).astype(np.float32),
        np.concatenate([p.features for p in items]))
