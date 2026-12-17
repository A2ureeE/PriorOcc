"""Geometry-only ray probe. Known labels, no learned model, no dataset scores."""
import numpy as np


def scene(rng, n, rays, noise):
    # Random principal-point offsets after cropping. Camera is level, 1.6m
    # above ground. Visible surfaces consist of a plane, a facade, and a verge.
    u, v = np.meshgrid(np.arange(44), np.arange(16))
    col, row = u.ravel(), v.ravel()
    shape = (n, col.size, rays)
    px = col[None, :, None] * 16 + rng.uniform(-.5, 15.5, size=shape)
    py = row[None, :, None] * 16 + rng.uniform(-.5, 15.5, size=shape)
    fx = rng.uniform(450., 610., size=(n, 1, 1))
    cx = rng.uniform(335., 369., size=(n, 1, 1))
    cy = rng.uniform(40., 125., size=(n, 1, 1))
    height = 1.6
    # An arbitrary vertical grid phase, so the ground never systematically
    # falls on one side of a voxel boundary across every scene.
    phase = rng.uniform(-.2, .2, size=(n, 1, 1))
    road = height * fx / np.maximum(py - cy, 1.e-6)
    wall = rng.uniform(12., 39., size=(n, 1, 1))
    depth = np.minimum(road, wall)
    nearest = depth.argmin(-1, keepdims=True)

    def select(a):
        return np.take_along_axis(a, nearest, axis=-1)

    def point(i, j, z):
        return np.stack((z, (cx - i) * z / fx, phase + height + (cy - j) * z / fx), -1)

    d = select(depth)
    truth = point(select(px), select(py), d)
    is_road = select(road) <= wall
    # Deliberately shared depth errors across all representations.
    jump = rng.integers(-noise, noise + 1, size=d.shape)
    lower = np.clip(np.floor(2 * d) * .5 + .5 * jump, 1., 44.5)
    legacy = point((col * 703 / 43)[None, :, None], (row * 255 / 15)[None, :, None], lower)
    centered = point((col * 16 + 7.5)[None, :, None], (row * 16 + 7.5)[None, :, None],
                     lower + .25)
    valid = ((truth[..., 2] >= -1) & (truth[..., 2] < 5.4) &
             (np.abs(truth[..., :2]) < 40).all(-1) & (d >= 1.) & (d < 45.))

    def cell(p):
        return np.floor((p + [40., 40., 1.]) / .4)

    result = {}
    for name, mask in [('ground', valid & is_road), ('facade', valid & ~is_road)]:
        def metrics(p):
            error = np.linalg.norm(p - truth, axis=-1)[mask].mean()
            hits = (cell(p) == cell(truth)).all(-1)[mask].mean()
            return round(float(error), 4), round(float(hits * 100), 2)
        result[name] = (int(mask.sum()), metrics(legacy), metrics(centered))
    return result


if __name__ == '__main__':
    print('Synthetic only. Eligible rays, V2 (mean m, exact voxel %), center (mean m, exact voxel %)')
    for rays in (1, 4, 16):
        for noise in (0, 1):
            print('returns', rays, 'bin jitter', noise,
                  scene(np.random.default_rng(223), 100, rays, noise))


def ambiguity(slope, wrong_class):
    """Independent 6-camera test. Competition between two depth hypotheses."""
    import runpy
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    posterior = runpy.run_path(str(Path(__file__).resolve().parents[2] /
         'projects/mmdet3d_plugin/models/model_utils/height_prior.py'))['height_posterior']
    rng = torch.Generator().manual_seed(223)
    b, n, h, w = 48, 6, 16, 44
    dims = (b, n, h, w)
    v = (torch.arange(h) * 16 + 7.5).view(1, 1, h, 1)
    cy = 70 + 20 * torch.rand(b, n, 1, 1, generator=rng)
    grade = torch.zeros_like(cy)
    grade[:, 0] = slope
    dy = (v - cy) / 550.
    ground = 1.6 / (dy + grade).clamp_min(.001)
    wall = 14 + 24 * torch.rand(b, n, 1, 1, generator=rng)
    gt = torch.minimum(ground, wall).expand(dims)
    road = (ground < wall).expand(dims)
    true = gt.mul(2).floor().div(2) + .25
    sign = (torch.rand(dims, generator=rng) > .5).float() * 2 - 1
    false = (true + sign * (true * .27 * 2).round() / 2).clamp(1.25, 44.75)
    heights = 1.6 - dy[:, :, None] * torch.stack((true, false), 2)
    # For half the rays the depth sensor is reliable. On other rays the
    # correct mode is nearly tied with a distractor, with independent noise.
    p = torch.where(torch.rand(dims, generator=rng) < .5, .9,
                    .40 + .20 * torch.rand(dims, generator=rng))
    prob = torch.stack((p, 1-p), 2).flatten(0, 1)
    label = torch.where(road ^ (torch.rand(dims, generator=rng) < wrong_class), 11, 15)
    sem = (.9 * F.one_hot(label, 17).float() + .1 / 17).permute(0, 1, 4, 2, 3).flatten(0, 1)
    # Same candidate set and image coordinates. Only semantics change.
    results = {}
    for name, query in [('depth', None), ('pooled', sem), ('shuffled', sem.roll(w//2, -1).roll(h//2, -2)),
                        ('semantic', sem)]:
        q = prob if query is None else posterior(prob, query, heights, [-1, 5.4], .8, anonymous=name == 'pooled')
        chosen = q[:, 0].reshape(dims) >= .5
        valid = (heights[:, :, 0] >= -1) & (heights[:, :, 0] < 5.4)
        if slope:
            valid[:, 1:] = False
        results[name] = [round(float(chosen[valid & mask].float().mean()*100), 2)
                         for mask in (road, ~road)]
    return results


if __name__ == '__main__':
    import torch
    torch.set_num_threads(2)
    print('Two-candidate depth selection accuracy %, ground then facade')
    for grade, error in [(0., .1), (0., .3), (.06, .1)]:
        print('grade', grade, 'label error', error, ambiguity(grade, error))
