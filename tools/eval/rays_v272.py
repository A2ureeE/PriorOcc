"""Observe the component of motion transverse to a prior camera ray.

Only current and earlier images, ego transforms, a predicted location
and a past-only guess enter tracking. All world points are in current ego
coordinates. No single ray is treated as a measurement of radial speed.
"""
import cv2
import numpy as np

SIZE = (704,256)
ACTOR = np.array([2,3,4,5,6,7,9,10])


def to_pixels(xyz,k,cam):
    """Lidar-time ego positions -> cubic crop raster, with its pixel-center convention."""
    xyz = np.asarray(xyz)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or k.shape!=(3,3) or cam.shape!=(4,4):
        raise ValueError('Need planar raster and calibrated 3D points')
    local = (xyz-cam[:3,3])@np.linalg.inv(cam[:3,:3]).T
    uvw = local@k.T
    z = local[:,2]
    xy = uvw[:,:2]/uvw[:,2:].clip(min=1.e-7)
    return (xy+.5)*.44-[.5,140.5],z


def tangent(xyz,k,cam,pixel,dt):
    """A matched past bearing imposes n . velocity = n . (xyz-camera) / dt."""
    if not .1<dt<1. or len(pixel)!=len(xyz):
        raise ValueError('Need one prior pixel per position')
    uv = (pixel+[.5,140.5])/.44-.5
    ray = np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(k).T@cam[:3,:3].T
    normal = np.stack((ray[:,1],-ray[:,0]),1)
    normal /= np.linalg.norm(normal,axis=1,keepdims=True).clip(min=1.e-10)
    value = (normal*(xyz[:,:2]-cam[:2,3])).sum(1)/dt
    return normal,value


def support(frame):
    """One continuous elevation per plausible mobile column, across all eight classes."""
    p = frame['body'].float().numpy()
    active = p.max(2)>1./18.
    x,y = np.nonzero(active)
    coord = x*200+y
    height = p[x,y]
    z = height@np.arange(16)/height.sum(1).clip(min=1.e-12)
    xyz = (np.stack([x,y,z],1)+.5)*.4+[-40.,-40.,-1.]
    prob = frame['peak'].float().numpy()[x,y][:,ACTOR]
    return coord,xyz,prob/prob.sum(1,keepdims=True).clip(min=1.e-12),height.max(1)


def legal(p,z):
    return (z>1.)&(z<45.)&np.isfinite(p).all(1)&((p>=0.)&(p<np.array(SIZE)-1)).all(1)


def interp(values,xy,wrong=False):
    if values.shape[:2]!=(16,44):
        raise ValueError('Unknown prior resolution')
    i = np.clip(xy*[43./703.,15./255.],[0.,0.],[43.,15.])
    left = np.floor(i).astype(int)
    right = np.minimum(left+1,[43,15])
    tx,ty = (i-left).T[:,:,None]
    a,b = left.T
    r,d = right.T
    if wrong:
        a,r = (a+22)%44,(r+22)%44
    return (1.-ty)*((1.-tx)*values[b,a]+tx*values[b,r])+ty*((1.-tx)*values[d,a]+tx*values[d,r])


def follow(current,previous,start,init):
    """Iterative subpixel correspondence and an independent backward check."""
    params = dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
    a,b = start.astype('f'),init.astype('f')
    dest,status,error = cv2.calcOpticalFlowPyrLK(current,previous,a,b,
                            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**params)
    valid = status[:,0].astype(bool)&legal(dest,np.full(len(dest),2.))
    back,returned,_ = cv2.calcOpticalFlowPyrLK(previous,current,np.where(valid[:,None],dest,init.astype('f')),
                           a.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**params)
    closure = np.linalg.norm(a-back,axis=1)
    valid &= returned[:,0].astype(bool)&np.isfinite(closure)&np.isfinite(error[:,0])
    return dest,valid,closure,error[:,0]


def observe(inputs,views,past,pose,dt,guess):
    ids,xyz,classes,strength = inputs
    if guess.shape!=(len(ids),2) or not np.isfinite(guess).all():
        raise ValueError('One past-only initial velocity per sample')
    old_xyz = xyz-np.column_stack((guess*dt,np.zeros(len(guess))))
    result = []
    for v in range(6):
        now,k,e,q = (x[v] for x in views)
        old,ko,eo,r = (x[v] for x in past)
        camera = pose@eo
        p,z = to_pixels(xyz,k,e)
        start,d = to_pixels(old_xyz,ko,camera)
        rows = np.flatnonzero(legal(p,z)&legal(start,d))
        if not len(rows):
            continue
        measured,ok,cycle,err = follow(now,old,p[rows],start[rows])
        sel = rows[ok]
        dst = measured[ok]
        normal,value = tangent(xyz[sel],ko,camera,dst,dt)
        def agreement(shifted):
            a = interp(q,p[sel],shifted)[:,ACTOR]
            b = interp(r,dst,shifted)[:,ACTOR]
            common = np.sqrt(np.maximum(0.,a*b))
            return common.sum(1),(common*classes[sel]).sum(1)
        amount,identity = agreement(False)
        roll,bad = agreement(True)
        result.append(np.column_stack((ids[sel],normal,value,cycle[ok],err[ok],
                            amount,identity,roll,bad,strength[sel],z[sel],np.full(len(sel),v))))
    return np.concatenate(result,0).astype('f') if result else np.zeros((0,13),np.float32)
