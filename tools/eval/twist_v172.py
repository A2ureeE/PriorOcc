"""Past-only ego forecasts, with camera-independent controls and grouped fits.

Only two measured 0.5s odometry increments are read by any predictor. The
optional learning data are high-frequency training poses, not additional
test-time measurements. All horizons are nominal, never future timestamps.
"""
from dataclasses import dataclass
import numpy as np
from tools.eval import ego_motion as motion

HORIZONS = np.arange(1,5)*.5


def log_se2(t):
    yaw = np.arctan2(t[1,0],t[0,0])
    return np.r_[motion.rotation(-yaw/2)@t[:2,2]/motion.chord_ratio(yaw),yaw]


def history(deltas,gaps):
    if (np.shape(deltas)!=(2,4,4) or np.shape(gaps)!=(2,) or not np.isfinite(deltas).all()
            or not np.isfinite(gaps).all() or np.any(np.asarray(gaps)<=.1)
            or np.any(np.asarray(gaps)>=1.)):
        raise ValueError('Exactly two measured past intervals are required')
    old,now = (motion.velocity(motion.fc.planar(d),g) for d,g in zip(deltas,gaps))
    return now,(now-old)*(2./sum(gaps))


def bounded_arc(deltas,gaps,*,decay=False,curvature=False):
    """Stop longitudinally before changing direction, keep measured sideslip.

    Optional attenuation is the integral of an acceleration with a one
    measured-interval half-life. Curvature mode keeps heading change per
    metre travelled fixed, not heading change per unit time.
    """
    v,a = history(deltas,gaps)
    t = HORIZONS
    delay = .5*gaps[-1]
    u = v[0]+a[0]*delay
    if u*v[0]<=0:
        signed = np.zeros(4)
    elif decay:
        tau = gaps[-1]/np.log(2.)
        drift = a[0]*tau
        stop = -tau*np.log1p(u/drift) if (u+drift)*u<0. else np.inf
        dt = np.minimum(t,stop)
        signed = u*dt+drift*(dt+tau*np.expm1(-dt/tau))
    else:
        dt = np.minimum(t,-u/a[0]) if u*a[0]<0 else t
        signed = (u+.5*a[0]*dt)*dt
    angle = v[2]*t
    if curvature and abs(v[0])>1.:
        angle = v[2]*signed/v[0]
    arc = np.stack([signed,v[1]*t,angle],1)
    return np.stack([np.eye(3),*(motion.integrate(x) for x in arc)])


def features(deltas,gaps):
    """Even longitudinal features, odd lateral/turn features.

    With no change in the observed velocities, all features vanish. This
    makes the forecast exactly constant-twist for that case. Preserve the
    identity for parked scenes. Signed features flip across a lateral mirror.
    """
    v,a = history(deltas,gaps)
    t = HORIZONS
    step = .5*t*(t+gaps[-1])
    speed = abs(v[0])
    forward = np.stack([a[0]*step,a[0]*step*(a[0]*v[0]<0),
                        v[0]*t*(abs(a[0])/(speed+1.))],1)
    sideways = np.stack([a[1]*step,v[0]*a[2]*t*step,
                         a[0]*v[2]*t*step],1)
    angular = np.stack([a[2]*step,a[0]*v[2]*np.sign(v[0])*step/(speed+1.),
                         a[1]*np.sign(v[0])*step/(speed+1.)],1)
    return t[:,None]*v[None,:],(forward,sideways,angular)


@dataclass(frozen=True)
class Estimate:
    scales: np.ndarray
    coef: np.ndarray

    def predict(self,deltas,gaps):
        base,desc = features(deltas,gaps)
        correction = (np.stack(desc,1)/self.scales*self.coef).sum(-1)
        return np.stack([np.eye(3),*(motion.integrate(r) for r in base+correction)])


def fit(descriptors,goals,groups):
    """One column for each horizon and component. Equal total weight per log.

    Robust ridge regression with one pseudo-observation per source log, in
    units of standard deviation of the physical regressors. The four poses
    share their observation weights within a sample via geometric error.
    """
    if len(descriptors)!=len(goals) or len(goals)!=len(groups) or len(set(groups))<2:
        raise ValueError('Expected calibration windows from at least two logs')
    x = np.stack([np.stack(a[1],1) for a in descriptors])
    y = np.asarray([[log_se2(m) for m in path] for path in goals])-np.stack([a[0] for a in descriptors])
    if x.shape!=(len(groups),4,3,3) or y.shape!=(len(groups),4,3):
        raise ValueError('Missing calibration axes')
    labels,counts = np.unique(groups,return_counts=True)
    sizes = dict(zip(labels,counts))
    base = np.asarray([1./sizes[g] for g in groups])
    base /= base.sum()
    scales = np.maximum(1.e-8,np.sqrt(np.einsum('n,nkcd->kcd',base,x*x)))
    z = x/scales
    weight = base
    for _ in range(5):
        gram = np.einsum('n,nkcd,nkce->kcde',weight,z,z)
        rhs = np.einsum('n,nkcd,nkc->kcd',weight,z,y)
        coef = np.linalg.solve(gram+np.eye(3)/len(labels),rhs[...,None])[...,0]
        error = ((z*coef).sum(-1)-y)*np.array([1.,1.,20.])
        dist = np.linalg.norm(error,axis=(1,2))
        weight = base/np.maximum(1.,dist/max(1.e-6,np.median(dist)))
        weight /= weight.sum()
    return Estimate(scales,coef)
