"""Batched trainable six-camera projection. All state belongs to the model."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Write(torch.autograd.Function):
    """Deposit low-rank ray contributions with bounded temporary storage.

    Each admitted depth has K coefficients. Rays carry K vectors of length C.
    Only offsets, the small coefficients and per-ray vectors survive forward.
    The backward is the transpose on the same discrete geometry.
    """

    @staticmethod
    def forward(ctx, weights, vectors, ray, target, count, block):
        if (vectors.ndim != 3 or weights.shape != (ray.numel(), vectors.shape[1])
                or ray.ndim != 1 or ray.shape != target.shape or count <= 0 or block <= 0
                or weights.dtype != vectors.dtype or target.dtype != torch.long
                or ray.dtype != torch.long or any(t.device != weights.device for t in (ray, target, vectors))):
            raise ValueError('Need a source and a destination for each coefficient row')
        ctx.save_for_backward(weights, vectors, ray, target)
        ctx.block = block
        result = vectors.new_zeros((count, vectors.size(2)))
        for i in range(0, len(ray), block):
            s = slice(i, i + block)
            value = (vectors.index_select(0, ray[s]) * weights[s, :, None]).sum(1)
            result.index_add_(0, target[s], value)
        return result

    @staticmethod
    def backward(ctx, derivative):
        weights, vectors, ray, target = ctx.saved_tensors
        dw = torch.empty_like(weights) if ctx.needs_input_grad[0] else None
        dx = torch.zeros_like(vectors) if ctx.needs_input_grad[1] else None
        for i in range(0, len(ray), ctx.block):
            s = slice(i, i + ctx.block)
            change = derivative.index_select(0, target[s])[:, None, :]
            if dw is not None:
                dw[s] = (vectors.index_select(0, ray[s]) * change).sum(-1)
            if dx is not None:
                dx.index_add_(0, ray[s], weights[s, :, None] * change)
        return dw, dx, None, None, None, None


def frustum(k, poses):
    """Endpoint rays of a 704-wide image cropped by 140 pixels at the top."""
    if (k.ndim != 4 or k.shape[1:] != (6, 3, 3) or poses.shape != (len(k), 6, 4, 4)
            or len(k) == 0 or k.device != poses.device or k.dtype != torch.float32 or poses.dtype != k.dtype):
        raise ValueError('Expected float32 camera intrinsics and sensor-to-ego transforms')
    with torch.autocast(device_type=k.device.type, enabled=False):
        d, v, u = torch.meshgrid(torch.arange(1., 45., .5, device=k.device),
                                 torch.linspace(0., 255., 16, device=k.device),
                                 torch.linspace(0., 703., 44, device=k.device), indexing='ij')
        rays = torch.stack([u * (1. / .44) * d, (v + 140.) * (1. / .44) * d, d], -1)
        e = poses.reshape(-1, 4, 4)
        rotation = e[:, :3, :3] @ torch.linalg.inv(k.reshape(-1, 3, 3))
        xyz = rays.reshape(1, -1, 3) @ rotation.transpose(1, 2) + e[:, None, :3, 3]
        return xyz.reshape(-1, 88, 16, 44, 3)


class Addresses(NamedTuple):
    admit: torch.Tensor
    physical: torch.Tensor
    column: torch.Tensor
    semantic: torch.Tensor
    compact: torch.Tensor
    same: torch.Tensor
    scale: torch.Tensor


def addresses(p, xyz):
    """Respect the distinct native visual and semantic rounding conventions."""
    if p.ndim != 2 or len(p) % 4224 or p.size(1) != 88 or xyz.shape != (*p.shape, 3):
        raise ValueError('Six complete cameras required')
    x, y, z = xyz.unbind(-1)
    q = (xyz - xyz.new_tensor([-40., -40., -1.])) / xyz.new_tensor([.4, .4, 6.4])
    ix, iy, iz = q.long().unbind(-1)
    live = (ix >= 0) & (ix < 200) & (iy >= 0) & (iy < 200) & (iz == 0)
    # Keep only two below-grid contextual samples per ray. Ties prefer near.
    low = live & (z < -1.)
    values = torch.where(low, p.detach(), -1.)
    one = values.argmax(1, keepdim=True)
    two = values.scatter(1, one, -1.).argmax(1, keepdim=True)
    idx = torch.arange(88, device=p.device)[None]
    take = live & (~low | (idx == one) | (idx == two))
    physical = take & (x >= -40.) & (x < 40.) & (y >= -40.) & (y < 40.) & (z >= -1.) & (z < 5.4)
    a, b, u = ((xyz - xyz.new_tensor([-40., -40., -1.])) * 2.5).floor().long().unbind(-1)
    valid = (a >= 0) & (a < 200) & (b >= 0) & (b < 200) & (u >= 0) & (u < 16)
    same = valid & (a == ix) & (b == iy)
    batch = torch.arange(len(p), device=p.device)[:, None] // 4224
    column = (batch * 200 + iy) * 200 + ix
    compact = ((batch * 100 + a // 2) * 100 + b // 2) * 8 + u // 2

    def total(mask):
        return (p * mask).sum(1).reshape(-1, 4224).sum(1)

    scale = total(live) / total(take).clamp_min(1.e-20)
    return Addresses(take, physical, column, valid, compact, same, scale)


def ratio(a, b):
    return a / torch.where(b > 0., b, torch.ones_like(b))


def ordered(mass, fraction):
    """Conservative excess sent to far depths, from the highest index first."""
    reverse = mass.flip(1)
    used = (reverse.cumsum(1) - reverse).flip(1)
    take = torch.minimum(mass, (fraction * mass.sum(1, keepdim=True) - used).clamp_min(0.))
    return torch.where((fraction > 0.) & (fraction < 1.), take - mass * fraction, 0.)


def balanced(mass, fraction):
    value = ordered(mass, fraction)
    plus, minus = value.clamp_min(0.), (-value).clamp_min(0.)
    a, b = plus.sum(1, keepdim=True), minus.sum(1, keepdim=True)
    total = torch.minimum(a, b)
    return plus * (total / a.clamp_min(1.e-20)) - minus * (total / b.clamp_min(1.e-20))


def appearance(mass, visual):
    """Camera-local 3x3 evidence evaluated against the center ray's depth CDF."""
    if mass.shape != (len(visual), 88) or len(mass) % 704 or visual.ndim != 2:
        raise ValueError('Expected 16 by 44 rays per camera')
    unit = ratio(mass, mass.sum(1, keepdim=True))
    rank = (unit.cumsum(1) - unit * .5).clamp(0., 1.)
    k = torch.arange(9, device=mass.device)
    dx, dy = k % 3 - 1, k // 3 - 1
    center = torch.arange(len(mass), device=mass.device)[:, None]
    row, col = center % 704 // 44 + dy, center % 44 + dx
    available = (row >= 0) & (row < 16) & (col >= 0) & (col < 44)
    ids = torch.where(available, center + dy * 44 + dx, center)
    neighbor = mass[ids]
    total = neighbor.sum(-1)
    far = ratio((neighbor * rank[:, None, :]).sum(-1), total).clamp(0., 1.)
    total = total * available
    weight = ratio(total, total.sum(1, keepdim=True))
    hi, lo = weight * far, weight * (1. - far)
    a, b = hi.sum(1, keepdim=True), lo.sum(1, keepdim=True)
    share = ratio(a, a + b).clamp(0., 1.)
    coef = torch.where((share > 0.) & (share < 1.), ratio(hi, a) - ratio(lo, b), 0.)
    difference = (coef[:, :, None] * (visual[ids] - visual[:, None, :])).sum(1)
    return share, difference


def write_visual(p, visual, sites, preference, block):
    mass = p * sites.physical
    share, difference = appearance(mass, visual)
    local = balanced(mass * sites.same, share)
    source = torch.stack([visual, difference, visual * preference.tanh()], 1)
    amount = torch.stack([p, ordered(mass, share), local], -1)
    ray, d = torch.where(sites.admit)
    grid = Write.apply(amount[ray, d], source, ray, sites.column[ray, d], len(sites.scale) * 40000, block)
    return grid.view(-1, 200, 200, visual.size(-1)).permute(0, 3, 1, 2) * sites.scale[:, None, None, None]


def write_prior(p, z, code, sites):
    """Map conditional categories to 2x2x2 parents and retain unknown support."""
    rank = (2. * p.cumsum(1) - p - 1.).clamp(-1., 1.)
    h = ((z - 2.2) / 3.2).clamp(-1., 1.)
    phi = torch.stack((torch.ones_like(rank), rank, 1. - rank.square(),
                       torch.log1p(88. * p) / math.log(89.), h, h.square()), -1)
    scores = torch.bmm(phi, code.view(-1, 6, 17))
    ray, d = torch.where(sites.semantic)
    mass = p[ray, d, None] * scores[ray, d].softmax(1)
    assigned = p.new_zeros((len(sites.scale) * 80000, 17)).index_add_(0, sites.compact[ray, d], mass)
    values = assigned / (1. + assigned.sum(1, keepdim=True))
    # Keep exact zero support and avoid the infinite derivative at zero.
    cue = torch.where(values > 0., values.clamp_min(1.e-20).sqrt(), 0.)
    return cue.view(-1, 80000, 17)


class Projection(nn.Module):
    def __init__(self, block=65536):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(259, 96), nn.SiLU(), nn.Linear(96, 102))
        self.channel = nn.Parameter(torch.zeros(64))
        self.block = block

    def forward(self, xyz, depth, visual, pyramid):
        n = len(depth)
        if (n == 0 or n % 6 or xyz.shape != (n, 88, 16, 44, 3) or depth.shape != (n, 88, 16, 44)
                or visual.shape != (n, 64, 16, 44) or pyramid.shape != (n, 256, 16, 44)):
            raise ValueError('Expected aligned visual, semantic and depth evidence from all six views')
        with torch.autocast(device_type=depth.device.type, enabled=False):
            def flat(v):
                return v.float().permute(0, 2, 3, 1).reshape(-1, v.size(1))
            p, x, image = flat(depth), flat(visual), flat(pyramid)
            samples = xyz.permute(0, 2, 3, 1, 4).reshape(-1, 88, 3).float()
            sites = addresses(p, samples)
            direction = (samples[:, -1] - samples[:, 0]) / 43.5
            code = self.net(torch.cat([F.layer_norm(image, (256,)), 4. * direction], 1))
            cue = write_prior(p, samples[:, :, 2], code, sites)
            grid = write_visual(p, x, sites, self.channel, self.block)
            return grid, cue
