"""Kinematics of the sensor frame using only the last two observed pose increments."""
import numpy as np
from tools.eval import ego_motion as ego, twist_v172 as legacy

MODES = ('refit','rate','decay','lateral','brake','present','consistent','resolved','full')
CELL = .4
BOUND = 40.


def rate(deltas,gaps):
    return legacy.history(deltas,gaps)


def extrapolate(deltas,gaps,arm):
    if arm not in MODES:
        raise ValueError('Unknown ego prediction rule')
    if arm=='refit':
        return ego.predict(deltas,gaps,'acceleration')
    if arm=='rate':
        return ego.predict(deltas,gaps,'rate')
    if arm=='decay':
        return legacy.bounded_arc(deltas,gaps,decay=True)
    v,a = rate(deltas,gaps)
    delay = .5*gaps[-1]
    speed = v[0]+delay*a[0]
    before = v[2]-.5*sum(gaps)*a[2]
    stop = np.inf
    if arm!='lateral':
        if speed*v[0]<=0.:
            stop = 0.
        elif a[0]*speed<0.:
            stop = -speed/a[0]
    if arm in ('lateral','brake'):
        confidence = 0.
    elif arm=='consistent':
        confidence = 2.*max(0.,v[2]*before)/max(1.e-20,before**2+v[2]**2)
    elif arm=='resolved':
        cells = (BOUND*v[2]*gaps[-1]/CELL)**2
        confidence = cells/(1.+cells)
    else:
        confidence = 1.
    rotations = v[2]+confidence*delay*a[2]
    out = [np.eye(3)]
    for j in range(4):
        t0,t1 = min(.5*j,stop), min(.5*(j+1),stop)
        dx = (speed+.5*a[0]*(t0+t1))*(t1-t0)
        omega = rotations + (a[2]*(j+.5)*.5 if arm=='full' else 0.)
        arc = np.array([dx,.5*v[1],.5*omega])
        out.append(ego.integrate(arc) @ out[-1])
    return np.stack(out)


def pose(deltas,gaps,arm):
    if gaps[0]<=0.:
        return deltas[1]
    return ego.Rollout(deltas[1],extrapolate(deltas,gaps,arm))
