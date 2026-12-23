"""Training-only class targets for the same returns used by BEVDepth."""
import torch


def point_classes(xyz, lidar_to_ego, bda, labels, visible, grid, return_index=False):
    """Look up an XYZ label before projecting the point into each camera."""
    cls, idx = _point_lookup(xyz, lidar_to_ego, bda, labels, visible, grid)
    good = (cls >= 0) & (cls < 17)
    cls = cls.masked_fill(~good, 255)
    if return_index:
        return cls, idx.masked_fill(~good, -1)
    return cls


def _point_lookup(xyz, lidar_to_ego, bda, labels, visible, grid):
    ego = xyz @ lidar_to_ego[:3, :3].T + lidar_to_ego[:3, 3]
    ranges = xyz.new_tensor([grid[axis][:2] for axis in 'xyz'])
    dims = xyz.new_tensor(labels.shape)
    # LSS has one height bin, but the supervision volume has 16.
    index = (((ego @ bda.T) - ranges[:, 0]) * dims /
             (ranges[:, 1] - ranges[:, 0])).floor().long()
    inside = ((index >= 0) & (index < dims.long())).all(dim=1)
    i, j, k = index.masked_fill(~inside[:, None], 0).unbind(1)
    cls = labels[i, j, k].long()
    good = inside & visible[i, j, k].bool()
    linear = (i * labels.size(1) + j) * labels.size(2) + k
    return cls.masked_fill(~good, 255), linear.masked_fill(~good, -1)


def nearest_surface(uvd, classes, size, stride, depth_bounds, indices=None):
    """One label per feature patch. Unknown foreground blocks farther labels."""
    height, width = size
    if height % stride or width % stride:
        raise ValueError('Surface target stride must divide the image size')
    u, v = uvd[:, :2].round().long().unbind(1)
    d = uvd[:, 2]
    ok = ((u >= 0) & (u < width) & (v >= 0) & (v < height) &
          (d >= depth_bounds[0]) & (d < depth_bounds[1]))
    patch = (v[ok] // stride) * (width // stride) + u[ok] // stride
    # Sort depth within patches in float64 to avoid binning adjacent depths.
    order = (patch.double() * (depth_bounds[1] + 1) + d[ok].double()).argsort()
    patch = patch[order]
    first = torch.ones_like(patch, dtype=torch.bool)
    first[1:] = patch[1:] != patch[:-1]
    result = classes.new_full((height // stride, width // stride), 255)
    winner = order[first]
    result.view(-1)[patch[first]] = classes[ok][winner]
    if indices is not None:
        voxels = indices.new_full(result.shape, -1)
        voxels.view(-1)[patch[first]] = indices[ok][winner]
        return result, voxels
    return result


def free_probes(xyz, lidar_to_ego, bda, labels, visible, grid, distances=(.8, 1.6, 3.2)):
    """Sample only in front of selected LiDAR hits, from the LiDAR origin."""
    d = xyz.new_tensor(distances)
    if not distances or min(distances) <= 0:
        raise ValueError('Free-space probe distances must be positive')
    length = xyz.norm(dim=-1, keepdim=True)
    scale = 1. - d / length.clamp_min(1e-6)
    probes = xyz[:, None] * scale[..., None]
    cls, idx = _point_lookup(probes.reshape(-1, 3), lidar_to_ego, bda,
                             labels, visible, grid)
    return idx.masked_fill(cls != 17, -1).view_as(scale).masked_fill(scale <= 0, -1)


def surface_pairs(uvd, classes, voxels, winner, size, stride, depth_bounds, pixel_links=None):
    """Training only. Two *pixels* in one patch, never two hits on one pixel.

    The old nearest return stays primary. Among the z-buffered pixels of
    that patch take the closest other visible class in a farther depth bin.
    Output [near bin, far bin, far class, far XYZ index]. Missing is -1.
    If requested, also record visible (XYZ index, depth bin) per pixel.
    """
    h, w = size
    lo, hi, step = depth_bounds
    u, v = uvd[:, :2].round().long().unbind(1)
    z = uvd[:, 2]
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z >= lo) & (z < hi)
    point = torch.where(valid)[0]
    pixel = v * w + u
    patch = v.div(stride, rounding_mode='floor') * (w // stride) + u.div(
        stride, rounding_mode='floor')
    bins = ((z - lo) / step).floor().long()
    result = winner.new_full((*winner.shape, 4), -1)
    if not point.numel():
        return result

    def closest(key, ids):
        order = (key[ids].double() * (hi + 1.) + z[ids].double()).argsort()
        ids = ids[order]
        first = torch.ones_like(ids, dtype=torch.bool)
        first[1:] = key[ids[1:]] != key[ids[:-1]]
        return ids[first]

    # Do not discard invalid classes before z-buffering: an unknown
    # foreground pixel must still occlude its background return.
    point = closest(pixel, point)
    if pixel_links is not None:
        num_bins = round((hi-lo)/step)
        measured = point[(voxels[point] >= 0) & (classes[point] >= 0) & (classes[point] < 17)]
        # Current grid: 640000 * 88 fits in int32. Keep the same z-buffer
        # winner for the bin and voxel, even at near-coincident returns.
        packed = voxels[measured] * num_bins + bins[measured]
        pixel_links.view(-1)[pixel[measured]] = packed.to(pixel_links.dtype)
    primary = winner.flatten()
    known = (primary >= 0) & (classes[primary.clamp_min(0)] < 17)
    result[..., 0].view(-1)[known] = bins[primary[known]]
    near = primary[patch[point]]
    other = ((near >= 0) & (classes[near] < 17) & (classes[point] < 17) &
             (classes[near] != classes[point]) & (bins[point] > bins[near]) &
             (pixel[point] != pixel[near]) & (voxels[point] >= 0))
    far = closest(patch, point[other])
    result.view(-1, 4)[patch[far], 1:] = torch.stack(
        (bins[far], classes[far], voxels[far]), -1)
    return result
