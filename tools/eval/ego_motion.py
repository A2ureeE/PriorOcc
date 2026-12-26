"""SE(2) forecasts from past measured odometry. No future timestamp inputs."""
from dataclasses import dataclass

import numpy as np

from tools.eval import forecast_priorocc_mini as fc

MODES = ('inertia', 'rate', 'acceleration', 'turn', 'chord')


def chord_ratio(yaw):
    # Translating along the arc differs from the endpoint chord.
    return np.sinc(yaw / (2 * np.pi))


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def velocity(delta, dt):
    if not .1 < dt < 1.:
        raise ValueError('Missing or nonconsecutive odometry')
    yaw = np.arctan2(delta[1, 0], delta[0, 0])
    v = rotation(-yaw/2) @ delta[:2, 2] / chord_ratio(yaw)
    return np.r_[v, yaw] / dt


def integrate(arc):
    yaw = arc[2]
    pose = np.eye(3)
    pose[:2, :2] = rotation(yaw)
    pose[:2, 2] = rotation(yaw/2) @ arc[:2] * chord_ratio(yaw)
    return pose


def predict(deltas, gaps, mode):
    """Two past ego increments and their measured durations -> t to t+{0..4}."""
    old, now = map(fc.planar, deltas)
    if mode == 'inertia':
        return np.stack([np.linalg.matrix_power(now,k) for k in range(5)])
    if mode not in MODES:
        raise ValueError(mode)
    u, v = velocity(old, gaps[0]), velocity(now, gaps[1])
    a = (v-u) * (2. / sum(gaps))
    if mode == 'rate':
        a[:] = 0.
    elif mode == 'acceleration':
        a[2] = 0.
    elif mode == 'chord':
        v = velocity(now @ old, sum(gaps)/2) / 2
        a[:] = 0.
    poses = [np.eye(3)]
    for k in range(4):
        # The current velocity sample is centered half an observed interval ago.
        rate = v + a * (gaps[-1]/2 + (k+.5)*.5)
        poses.append(integrate(rate*.5) @ poses[-1])
    return np.stack(poses)


@dataclass(frozen=True)
class Rollout:
    # Preserve the measured previous -> anchor map for temporal registration.
    delta: np.ndarray
    forecast: np.ndarray


def extrapolate(deltas, gaps, mode):
    if mode == 'inertia' or len(deltas) < 2:
        return deltas[-1] if len(deltas) else np.eye(4)
    return Rollout(deltas[-1], predict(deltas, gaps, mode))


def unpack(odom):
    if isinstance(odom, Rollout):
        return odom.delta, odom.forecast
    return odom, None
