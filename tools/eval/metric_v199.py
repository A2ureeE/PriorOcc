"""Allocate vertical samples by squared 3D displacement inside the occupancy volume."""
import numpy as np
from tools.eval.grid_v199 import WIDTH, HEIGHT, ROWS, COLS, check

LOW = np.array([-40., -40., -1.])
HIGH = np.array([40., 40., 5.4])
DEPTH = np.arange(88)*.5+1.25
PREFIX = np.r_[0., np.cumsum(DEPTH**2)]
Y = np.arange(HEIGHT, dtype=np.float64)+.5
X = (np.arange(COLS, dtype=np.float64)+.5)*WIDTH/COLS


def end_depth(direction, origin):
    """First slab exit from an interior camera. Negative directions include the low edge."""
    check(np.all((LOW < origin) & (origin < HIGH)), 'Camera must lie inside the task volume')
    result = np.full(direction.shape[:-1], np.inf)
    for j in range(3):
        vec = direction[..., j]
        target = np.where(vec < 0, LOW[j], HIGH[j])
        limit = np.divide(target-origin[j], vec, out=np.full_like(result, np.inf), where=vec != 0)
        np.nextafter(limit, np.inf, where=vec < 0, out=limit)
        np.minimum(result, limit, out=result)
    return result


def weights(k, s2e):
    """Sum |dP/dy|^2 across legal distances and all 44 output columns, per native row."""
    check(k.shape == (3, 3) and s2e.shape == (4, 4) and np.isfinite(k).all() and np.isfinite(s2e).all(),
          'Expected a finite pinhole calibration')
    ray = np.asarray(s2e[:3, :3], np.float64) @ np.linalg.inv(np.asarray(k, np.float64))
    direction = (ray[:, 0]*(X[None, :, None]-.5) +
                 ray[:, 1]*(Y[:, None, None]-.5) + ray[:, 2])
    limit = end_depth(direction, s2e[:3, 3])
    count = np.searchsorted(DEPTH, limit, side='left')
    return PREFIX[count].sum(axis=1)*np.dot(ray[:, 1], ray[:, 1])


def quantile(values):
    """The high-resolution squared error optimum has row density proportional to w^(1/3)."""
    check(values.shape == (HEIGHT,) and np.all(np.isfinite(values)) and np.all(values > 0),
          'Expected a positive weight per physical image row')
    mass = np.r_[0., np.cumsum(np.cbrt(values))]
    return np.interp(np.linspace(0., mass[-1], ROWS+1), mass, np.arange(HEIGHT+1))


def edges(k, s2e, return_weights=False):
    check(k.shape == (6, 3, 3) and s2e.shape == (6, 4, 4), 'Expected six cameras')
    score = np.stack([weights(K, rt) for K, rt in zip(k, s2e)])
    bounds = np.stack(list(map(quantile, score)))
    return (bounds, score) if return_weights else bounds


def squared_error(boundaries, weight):
    """Absolute displacement objective on native pixel centres. Also report retained mass."""
    row = np.searchsorted(boundaries, Y, side='right')-1
    active = (row >= 0) & (row < ROWS)
    centres = .5*(boundaries[:-1]+boundaries[1:])
    residual = Y[active]-centres[row[active]]
    return float(weight[active] @ residual**2), float(weight[active].sum())
