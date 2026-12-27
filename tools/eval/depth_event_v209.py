"""Training-only censoring of the nearest depth when another visible moving-category return exists."""
from pathlib import Path

import numpy as np
import torch

from tools.eval import windows_v173 as windows

MODES = ('horizontal', 'vertical', 'own', 'opposite', 'any', 'occupancy')
MOVABLE = (2, 3, 4, 5, 6, 7, 9, 10)


def project(points, lidar_s2e, camera_s2e, intrinsics, sizes):
    """Use the exact v173 FP32 camera math, retaining four quadrant minima instead of one."""
    if (points.ndim != 2 or points.shape[1] != 3 or lidar_s2e.shape != (4, 4)
            or camera_s2e.shape != (6, 4, 4) or intrinsics.shape != (6, 3, 3)
            or sizes.shape != (6, 2) or np.any(sizes <= 0) or not np.isfinite(points).all()):
        raise ValueError('Invalid sensor projection')
    xyz1 = np.concatenate((points, np.ones((len(points), 1), np.float32)), axis=1)
    transform = windows.adapter['_transform']
    ego = transform(lidar_s2e, xyz1.T)
    output = np.full((6, 4, 16, 44), np.inf, dtype=np.float32)
    for dst, pose, k, (h, w) in zip(output, camera_s2e, intrinsics, sizes):
        xyz = transform(np.linalg.inv(pose), ego).T[:, :3]
        xyz = xyz[(xyz[:, 2] >= 1.) & (xyz[:, 2] < 45.)]
        z = xyz[:, 2]
        u = (k[0, 0]*xyz[:, 0]/z + k[0, 2] + .5) * (704/int(w))
        v = (k[1, 1]*xyz[:, 1]/z + k[1, 2] + .5) * (256/int(h))
        col = np.floor(u/8).astype(np.int32)
        row = np.floor(v/8).astype(np.int32)
        inside = (col >= 0) & (col < 88) & (row >= 0) & (row < 32)
        a, b = row[inside], col[inside]
        np.minimum.at(dst, ((b % 2)*2+(a % 2), a//2, b//2), z[inside])
    output[~np.isfinite(output)] = 0.
    return torch.from_numpy(output)


class Projector:
    """Use only the calibrated train data. No extra scan reads or proxy labels."""
    def __init__(self, dataset):
        if not isinstance(dataset, windows.StudentWindows) or not dataset.training or dataset.split != 'train':
            raise ValueError('Use the raw training windows')
        self.data = dataset

    def frame(self, token, path, k, s2e):
        ds = self.data
        if token not in ds._lookup:
            raise ValueError('Unknown training anchor')
        i = ds._lookup[token]
        if (str(path) != ds._lidar[i] or not np.array_equal(k, ds._k[i])
                or not np.array_equal(s2e, ds._s2e[i])):
            raise ValueError('Unexpected camera or sensor metadata')
        scan = np.fromfile(path, dtype=np.float32)
        if len(scan) == 0 or len(scan) % 5 or Path(path).stat().st_size != scan.nbytes:
            raise ValueError('Truncated LiDAR record')
        return project(scan.reshape(-1, 5)[:, :3], ds._lidar_pose[i], s2e, ds._raw_k[i], ds._size[i])


def unpack(z):
    if z.ndim != 4 or z.shape[1:] != (4, 16, 44) or z.dtype != torch.float32:
        raise ValueError('Expected camera-major [N,4,16,44] FP32 depths')
    valid = (z >= 1.) & (z < 45.)
    near = torch.where(valid, z, 45.).amin(1)
    near = torch.where(near < 45., near, 0.)
    bins = torch.where(valid, ((z-1.)*2).long(), -1)
    return near, bins.movedim(1, 0).reshape(4, -1)


def candidates(z, mode):
    """Same horizontal half pools both rows. Opposite swaps the horizontal halves."""
    if z.ndim != 2 or z.shape[0] != 4:
        raise ValueError('Expected four sensor slots')
    values = torch.where(z >= 0, z, 99)
    if mode == 'own':
        return values
    if mode == 'horizontal' or mode == 'opposite':
        a = values.reshape(2, 2, -1).amin(1)
        if mode == 'opposite':
            a = a.flip(0)
        return a.repeat_interleave(2, dim=0)
    if mode == 'vertical':
        return values.reshape(2, 2, -1).amin(0).repeat(2, 1)
    raise ValueError('Unknown spatial correspondence')


@torch.no_grad()
def selection(sensor, hits, mode, *, guard=True):
    """Protect every class with a visible moving-category surface near the nearest return."""
    d, c = hits
    if (sensor.ndim != 2 or sensor.shape[0] != 4 or sensor.shape != c.shape or
            d.shape != c.shape or mode not in MODES):
        raise ValueError('Unexpected target dimensions or mode')
    moving = ((c >= 2) & (c <= 7)) | (c == 9) | (c == 10)
    z = torch.where(sensor >= 0, sensor, 99)
    anchor = z.amin(0)
    separated = moving & (anchor < 88) & (d-anchor >= 3)
    protected = (moving & ((d-anchor).abs() <= 1)).any(0)
    if mode == 'occupancy':
        same = torch.ones_like(separated)
    elif mode == 'any':
        same = ((z[:, None]-d[None]).abs() <= 1).any(0)
    else:
        same = (candidates(sensor, mode)-d).abs() <= 1
    selected = separated & same
    if guard:
        selected &= ~protected
    return anchor, selected


def event_delta(p, hits, sensor, mode, *, guard=True):
    """Add this value to the baseline NLL, preserving its valid-cell denominator and clamp.

    For each qualified cell replace -log(p_near) by -log(p_near + sum(p_extra)).
    Duplicate extra *bins* are counted once even if multiple quadrants or classes coincide.
    """
    n, bins, h, w = p.shape
    if bins != 88 or sensor.shape != (4, n*h*w):
        raise ValueError('Invalid depth probability or quadrant count')
    d = hits[0]
    anchor, selected = selection(sensor, hits, mode, guard=guard)
    extra = torch.where(selected, d, -1).sort(dim=0).values
    first = torch.cat(((extra[:1] >= 0), extra[1:] != extra[:-1]), dim=0)
    valid = first & (extra >= 0)
    # Keep the depth axis as a view. No dense [pixel,depth,class] intermediate.
    targets = torch.cat((anchor[None], extra), dim=0).clamp(0, bins-1)
    values = p.gather(1, targets.view(5, n, h, w).transpose(0, 1)).transpose(0, 1).reshape(5, -1)
    near = values[0]
    other = (values[1:]*valid).sum(0)
    delta = near.clamp_min(1.e-6).log()-(near+other).clamp_min(1.e-6).log()
    active = valid.any(0)
    return torch.where(active, delta, 0.).sum()/(anchor < 88).sum().clamp_min(1)
