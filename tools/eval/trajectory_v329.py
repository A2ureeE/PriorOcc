"""Shared, measured-pose-only ego paths for early-prior and M1 controls."""
import numpy as np
from tools.eval import coordinate_v328 as base

MODES = ('original','consistent','limited')


def limited(delta,gaps):
    v,a = base.rate(delta,gaps)
    # Preserve the same current angular velocity as the consistency arm.
    consistent = base.extrapolate(delta,gaps,'consistent')
    yaw = np.arctan2(consistent[1,1,0],consistent[1,0,0])
    u = v[0]+a[0]*.5*gaps[-1]
    tau = gaps[-1]/np.log(2.)
    drift = a[0]*tau
    if u*v[0]<=0.:
        stop = 0.
    elif (u+drift)*u<0.:
        stop = -tau*np.log1p(u/drift)
    else:
        stop = np.inf
    t = np.minimum(np.arange(5)*.5,stop)
    distances = u*t+drift*(t+tau*np.expm1(-t/tau))
    poses = [np.eye(3)]
    for d in np.diff(distances):
        poses.append(base.ego.integrate(np.array([d,v[1]*.5,yaw]))@poses[-1])
    return np.stack(poses)


def paths(deltas,gaps):
    if gaps[0]<=0.:
        return {k:deltas[-1] for k in MODES}
    return dict(original=base.pose(deltas,gaps,'refit'),consistent=base.pose(deltas,gaps,'consistent'),
                limited=base.ego.Rollout(deltas[-1],limited(deltas,gaps)))
