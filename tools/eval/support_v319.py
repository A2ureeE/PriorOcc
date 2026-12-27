"""Learn which visual channels should reach a semantic surface before BEV decoding."""
from typing import NamedTuple
import torch

from tools.eval import rays_v317 as rays, channel_v299 as old

ARMS = ('surface', 'wrong', 'depth', 'residual_surface', 'residual_wrong', 'residual_depth')


class RayFrame(NamedTuple):
    grid: torch.Tensor
    cue: torch.Tensor
    image: torch.Tensor
    ray: torch.Tensor
    column: torch.Tensor
    amount: torch.Tensor
    options: dict
    constant: torch.Tensor


def zero_sum(mass, support):
    """Center over admitted depths and remove one-sided floating point residue."""
    if mass.ndim != 2 or mass.shape != support.shape:
        raise ValueError('Incompatible depth and foreground support')
    total = mass.sum(1, keepdim=True)
    mean = (mass * support).sum(1, keepdim=True) / total.clamp_min(1.e-20)
    signed = mass * (support - mean)
    up, down = signed.clamp_min(0.), (-signed).clamp_min(0.)
    a, b = up.sum(1, keepdim=True), down.sum(1, keepdim=True)
    both = torch.minimum(a, b)
    return up * (both / a.clamp_min(1.e-20)) - down * (both / b.clamp_min(1.e-20))


def occupancy(cam, student, swap=False):
    image = cam.image
    if student.kind == 'displaced' or swap:
        image = old.m.shift(image)
    return rays.ray.shift(*student.field(image, cam.direction, cam.origin, cam.p)).sigmoid()


def prepare(net, frame, students, constant, check=False, probe=False):
    mat, cam = old.field.decompose(net, old.trained.occupancy.model_defs.NoPrior(), *frame)
    grid = old.field.visual.distribute(mat, 'blind')
    row, d, col, valid = old.geom.restrict(mat.sites, mat.physical, mat.valid, mat.loc)
    appearance = old.x.o.flatten(mat.x)
    plan = old.field.visual.companion.pair(cam.p * mat.physical, mat.z.softmax(1), appearance,
                                           old.field.visual.lift.VIEW, 'blind').allocation
    mass = cam.p * valid
    near = old.balance(mass, plan.share)
    space = (mass - near.abs()).clamp_min(0.)
    h = occupancy(cam, students['surface'])
    other = occupancy(cam, students['wrong'])
    strength = dict(surface=h, wrong=other, depth=cam.p)
    if probe:
        strength['shift'] = occupancy(cam, students['surface'], True)
    scale = mat.scale.view(1)
    choices = {}
    for mode, likelihood in strength.items():
        for name, budget in ((mode, mass), ('residual_' + mode, space)):
            signed = zero_sum(budget, likelihood)
            if check:
                torch.testing.assert_close(signed.sum(1), torch.zeros_like(signed[:, 0]), rtol=0., atol=3.e-6)
                if (signed.abs() > budget + 2.e-6).any() or not signed.isfinite().all():
                    raise ValueError('Overdrawn redistribution')
            choices[name] = signed[row, d] * scale
    cue = old.field.trace('height', mat, cam, students['height'], check)
    return RayFrame(grid, cue, appearance, row, col, near[row, d] * scale, choices, constant)


def compact(bundle):
    half = lambda a: a.half().cpu()
    return RayFrame(half(bundle.grid), half(bundle.cue), half(bundle.image), bundle.ray.int().cpu(),
                    bundle.column.int().cpu(), bundle.amount.cpu(),
                    {k:v.cpu() for k,v in bundle.options.items()},bundle.constant.cpu())


def deposit(bundle, weight, amount):
    if weight.shape != (64,) or amount.shape != bundle.ray.shape:
        raise ValueError('Need one preference per channel and one scalar per admitted sample')
    x = bundle.image.to(weight.device, dtype=torch.float32) * weight.tanh()
    tokens = x.index_select(0, bundle.ray.to(weight.device)) * amount.to(weight.device)[:, None]
    delta = tokens.new_zeros((40000, 64)).index_add_(0, bundle.column.to(weight.device), tokens)
    return delta.T.reshape(1, 64, 200, 200)


def write(bundle, arm, weight):
    out = bundle.grid.to(weight.device, dtype=torch.float32)
    if arm.startswith('residual_') or arm == 'refit':
        out = out + deposit(bundle, bundle.constant.to(weight.device), bundle.amount)
    if arm != 'refit':
        out = out + deposit(bundle, weight, bundle.options[arm])
    return out
