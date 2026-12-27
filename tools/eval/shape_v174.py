"""Whole-component displacement from current and two earlier spatial posteriors.

No assignment, pose or measurement from a future frame is used here.
All positions are in metres in anchor ego axes, XY ordered as the voxel grid.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial.distance import cdist


AXES = np.array([[1.,0.],[0.,1.],[1.,1.],[1.,-1.]])
AXES /= np.linalg.norm(AXES,axis=1,keepdims=True)
LEVELS = np.array([.1,.3,.5,.7,.9])


@dataclass
class Shape:
    cls: int
    index: np.ndarray
    group: np.ndarray
    xy: np.ndarray
    weight: np.ndarray
    size: np.ndarray
    image: np.ndarray

    @property
    def count(self):
        return len(self.size)

    def pool(self,x):
        result = np.zeros((self.count,x.shape[1]))
        np.add.at(result,self.group,self.weight[:,None]*x[self.index])
        return result


def unit(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))


def components(frame,cls):
    if cls not in (4,7):
        raise ValueError('Only car and pedestrian footprints')
    xy = frame['xy'].astype(np.int64).reshape(-1,2)
    rows = np.flatnonzero((frame['label']==cls).any(1))
    if not len(rows):
        return Shape(cls,rows,rows,np.empty((0,2)),np.empty(0),np.empty(0),np.empty((0,0)))
    coords = xy[rows]
    mask = np.zeros((200,200),bool)
    mask[tuple(coords.T)] = True
    numbered,n = label(mask,np.ones((3,3)))
    group = numbered[tuple(coords.T)]-1
    mass = frame['scores'][rows,:,int(cls==7)].astype(float).sum(1)
    if not np.isfinite(mass).all() or mass.min()<=0:
        raise ValueError('The predicted class must have positive mass')
    size = np.bincount(group,weights=mass,minlength=n)
    part = Shape(cls,rows,group,(coords+.5-100)*.4,mass/size[group],size,None)
    part.image = unit(part.pool(frame['camera'].astype(float)))
    return part


def profiles(part,pose):
    """Weighted inverse-CDF samples in four projections of each whole footprint."""
    xy = part.xy@pose[:2,:2].T+pose[:2,2]
    p = xy@AXES.T
    first = np.cumsum(np.bincount(part.group))-np.bincount(part.group)
    last = first+np.bincount(part.group)-1
    q = []
    for axis in p.T:
        order = np.lexsort((axis,part.group))
        mass = part.weight[order]
        # The cumulative probability within each component occupies an
        # interval [i,i+1]. Clamp interpolation to that component's own CDF.
        cdf = mass.cumsum()-.5*mass
        u = np.arange(part.count)[:,None]+LEVELS
        points = np.clip(u,cdf[first,None],cdf[last,None])
        q.append(np.interp(points,cdf,axis[order]))
    q = np.stack(q,axis=1)
    # AXES.T @ AXES == 2I. Translation, then the residual shape.
    center = q.mean(2)@AXES*.5
    centered = q-(center@AXES.T)[:,:,None]
    return center,centered.reshape(part.count,-1)


def match(now,prior,representation,pose,dt):
    """Mutually nearest shapes within the previous kinematic search range."""
    blank = np.zeros((now.count,2))
    if not now.count or not prior.count:
        return blank,blank
    if now.cls!=prior.cls or not (0<dt<2):
        raise ValueError('Invalid history')
    here,a = representation
    then,b = profiles(prior,pose)
    distance = cdist(here,then)
    limit = dt*(15.6 if now.cls==4 else 4.8)
    extent = .4+.5*(np.abs(a).mean(1)[:,None]+np.abs(b).mean(1)[None])
    deformation = cdist(a,b,metric='cityblock')/(a.shape[1]*extent)
    x,y = now.size[:,None],prior.size[None]
    energy = distance/limit+deformation+np.abs(x-y)/(x+y)
    energy[distance>limit] = np.inf
    image = 1.-np.clip(now.image@prior.image.T,-1.,1.)
    image[(np.linalg.norm(now.image,axis=1)==0)[:,None]|
          (np.linalg.norm(prior.image,axis=1)==0)[None]] = 0.
    def velocity(cost):
        i = np.arange(now.count)
        j = cost.argmin(1)
        keep = (i==cost.argmin(0)[j]) & np.isfinite(cost[i,j])
        return np.where(keep[:,None],(here-then[j])/dt,0.)
    return velocity(energy+image),velocity(energy)


def agree(v,w,dt1,dt2):
    """Fit a line through the present location if the two velocity estimates agree."""
    difference = np.linalg.norm(v-w,axis=1)
    speed = .5*(np.linalg.norm(v,axis=1)+np.linalg.norm(w,axis=1))
    good = (difference<=speed)&((v*w).sum(1)>0.)
    both = (v*dt1**2+w*dt2**2)/(dt1**2+dt2**2)
    return np.where(good[:,None],both,0.)


def resolve(now,history):
    if len(history)!=2 or not 0<history[0][2]<history[1][2]<2:
        raise ValueError('Expected two chronological lags')
    if not now.count:
        return {key:np.zeros((0,2)) for key in ('one','whole','no_camera')}
    q = profiles(now,np.eye(3))
    (v,r),(w,s) = [match(now,old,q,t,dt) for old,t,dt in history]
    dt1,dt2 = [dt for _,_,dt in history]
    return dict(one=v,whole=agree(v,w,dt1,dt2),no_camera=agree(r,s,dt1,dt2))


def destinations(xyz,velocity,seconds):
    """Nearest shifted source indices. Sentinel -1 denotes a point outside the grid."""
    dst = xyz[:,:2]+np.rint(velocity*seconds/.4).astype(np.int64)
    valid = ((dst>=0)&(dst<200)).all(1)
    return np.where(valid,(dst[:,0]*200+dst[:,1])*16+xyz[:,2],-1)
