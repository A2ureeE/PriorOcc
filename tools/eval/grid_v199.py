"""Geometry-only nonuniform row maps. Physical coordinates use original JPEG pixel edges."""
import numpy as np
import torch

BASELINES = ('full', 'center', 'bottom')
CANDIDATES = ('axis', 'horizon', 'torso', 'band')
MODES = (*BASELINES, *CANDIDATES)
HEIGHT, WIDTH = 900, 1600
ROWS, COLS = 16, 44


def check(valid, message):
    if not valid:
        raise ValueError(message)


def horizon(k, s2e):
    """Intersection of ego-horizontal directions with the optical-axis column."""
    if (k.shape != (6, 3, 3) or s2e.shape != (6, 4, 4)
            or not np.isfinite(k).all() or not np.isfinite(s2e).all()
            or (k[:, 1, 1] <= 0).any() or (k[:, 0, 0] <= 0).any()
            or (np.abs(s2e[:, 2, 1]) < .4).any()):
        raise ValueError('Expected six calibrated, approximately upright cameras')
    return k[:, 1, 2]+.5-k[:, 1, 1]*s2e[:, 2, 2]/s2e[:, 2, 1]


def edges(k, s2e, mode):
    """Construct six 17-edge row partitions. The inputs contain no targets or image content."""
    k, s2e = np.asarray(k, np.float64), np.asarray(s2e, np.float64)
    h = horizon(k, s2e)
    check(mode in MODES, 'Unknown vertical map')
    fy = k[:, 1, 1]
    if mode in BASELINES:
        top = dict(full=0., center=70., bottom=140.)[mode]
        return np.tile((np.arange(17)*16+top)*HEIGHT/(256 if mode == 'full' else 396), (6, 1))
    if mode == 'band':
        low = np.clip(h-.09*fy, 180., 430.)
        high = np.clip(h+.21*fy, 650., 830.)
        grid = np.column_stack((np.zeros(6), low*.5, np.linspace(low, high, 13).T,
                                (high+HEIGHT)*.5, np.full(6, HEIGHT)))
    else:
        middle = dict(axis=k[:, 1, 2]+.5, horizon=h, torso=h+.06*fy)[mode]
        c = np.clip(middle/HEIGHT, .35, .75)[:, None]
        a = np.clip(.025*fy*ROWS/HEIGHT, .42, .70)[:, None]
        delta = np.linspace(0., 1., 17)[None]-c
        side = np.where(delta < 0., c, 1.-c)
        grid = HEIGHT*(c+delta*(a+(1.-a)*(delta/side)**2))
        grid[:, 0], grid[:, -1] = 0., HEIGHT
    check(grid.shape == (6, 17) and (np.diff(grid, axis=1) > 0).all(), 'Invalid row ordering')
    return grid


def row_coordinates(grid, coordinate):
    """Map native JPEG y-edge positions to continuous row numbers. Outside stays outside."""
    return np.interp(coordinate, grid, np.arange(17), left=-np.inf, right=np.inf)


def vertical_samples(k, grid, angular=False):
    """Native y at the two quadrant centres and the row centre. Subtract .5 to index a pixel."""
    check(grid.shape == (6, 17) and (np.diff(grid, axis=1) > 0).all(), 'Invalid row ordering')
    fy = k[:, 1, 1, None]
    centre = k[:, 1, 2, None]+.5
    domain = np.arctan((grid-centre)/fy) if angular else grid
    positions = domain[None, :, :-1] + np.diff(domain, axis=1)[None]*np.array([.25, .5, .75])[:, None, None]
    return centre[None]+fy[None]*np.tan(positions) if angular else positions


def ray_inputs(k, s2e, grid, angular=False):
    """Return centre points and independent left/right, top/bottom offsets in physical space."""
    v = torch.as_tensor(vertical_samples(k, grid, angular)-.5, dtype=torch.float32)
    rt, K = torch.as_tensor(s2e, dtype=torch.float32), torch.as_tensor(k, dtype=torch.float32)
    ray = rt[:, :3, :3] @ torch.linalg.inv(K)
    u = (torch.arange(44)+.5)*(WIDTH/COLS)-.5
    d = torch.arange(88, dtype=torch.float32).view(1, 88, 1, 1, 1)*.5+1.25
    a, b, offset = [ray[:, None, None, None, :, i] for i in range(3)]
    centre = d*(a*u.view(1, 1, 1, 44, 1)+b*v[1, :, None, :, None, None]+offset)
    points = centre+rt[:, None, None, None, :3, 3]
    dx = d*a*(.25*WIDTH/COLS)
    low = d*b*(v[0]-v[1])[:, None, :, None, None]
    high = d*b*(v[2]-v[1])[:, None, :, None, None]
    return points, dx, low, high


def offsets(dx, low, high):
    return (-dx+low, -dx+high, dx+low, dx+high)


def depths(ego, s2e, k, grid):
    """Nearest camera Z in the actual row boundaries, ignoring out-of-frustum returns."""
    output = np.full((6, 16, 44), np.inf, np.float64)
    for dst, rt, intr, boundaries in zip(output, s2e, k, grid):
        pose = np.linalg.inv(rt)
        xyz = ego @ pose[:3, :3].T + pose[:3, 3]
        xyz = xyz[(xyz[:, 2] >= 1.) & (xyz[:, 2] < 45.)]
        uvz = xyz @ intr.T
        x, y = (uvz[:, :2]/uvz[:, 2:] + .5).T
        col = np.floor(x*COLS/WIDTH).astype(int)
        row = np.searchsorted(boundaries, y, side='right')-1
        use = (0 <= col) & (col < COLS) & (0 <= row) & (row < ROWS)
        np.minimum.at(dst, (row[use], col[use]), xyz[use, 2])
    output[~np.isfinite(output)] = 0.
    return output
