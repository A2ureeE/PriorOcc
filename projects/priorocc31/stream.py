"""PriorOcc online inference with one early semantic student and a measured ego path.

The public entry point is Stream.predict(frame). Input images are cropped
six-camera CPU uint8. Scene starts have both gaps zero. The other two
odometry inputs always end at the current frame, including during replay.
"""
import numpy as np
import torch

from tools.eval import stream_v321 as packed, ego_motion as ego, twist_v172 as twist


def path(delta,gaps,original):
    """Speed at the observation, half-life equal to the most recent sample interval."""
    if gaps[0]<=0.:
        return original
    now,accel = twist.history(delta,gaps)
    dt = gaps[-1]
    prev_turn = now[2]-.5*sum(gaps)*accel[2]
    agreement = 2.*max(0.,now[2]*prev_turn)/max(1.e-20,now[2]**2+prev_turn**2)
    angle = .5*(now[2]+agreement*.5*dt*accel[2])
    v = now[0]+.5*dt*accel[0]
    tau = dt/np.log(2.)
    drift = accel[0]*tau
    stop = np.inf
    if v*now[0]<=0.:
        stop = 0.
    elif (v+drift)*v<0.:
        stop = -tau*np.log1p(v/drift)
    t = np.minimum(np.arange(5)*.5,stop)
    distance = v*t+drift*(t+tau*np.expm1(-t/tau))
    poses = [np.eye(3)]
    for dx in np.diff(distance):
        poses.append(ego.integrate(np.array([dx,.5*now[1],angle]))@poses[-1])
    return ego.Rollout(delta[-1],np.stack(poses))


def inputs(frame):
    return (frame.k[None],frame.extrinsics[None],frame.motion.numpy(),frame.gaps.numpy())


class Stream(packed.Stream):
    def __init__(self,source,root=packed.ROOT,seed=0):
        super().__init__(source,root,seed,prepared=True)

    def observe_camera(self,rgb,geometry,seed):
        now,original,cold,cue = super().observe_camera(rgb,geometry,seed)
        # Evaluate while the current camera result transfers to the CPU. Keep
        # the original stream's input validation and cold-start behavior.
        return now,path(*geometry[2:],original),cold,cue

    @torch.inference_mode()
    def predict(self,frame):
        return self.step(frame.rgb,inputs(frame))
