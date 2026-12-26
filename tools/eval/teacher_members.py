"""Train-only conditional supervision for directly mapped movable categories.

This term is additive to the existing surface objective and v10.9 foreground
loss. The caller applies the training coefficient once. No learned mapping,
test-time teacher, per-cell renormalization over members or new model weights.
"""
import torch

from tools.eval import city_supervision as cs


MODES = ('soft', 'wrong', 'masked', 'hard')
GROUPED = ('stop','row','ordinary','tied')
MEMBERS = (2, 3, 4, 6, 7, 10)  # bicycle, bus, car, motorcycle, pedestrian, truck
_CITY = (18, 15, 13, 17, 11, 14)


def row_control(mass):
    """Keep the foreground amount at each site, replace only the mix within a row."""
    total = mass.sum(1,keepdim=True)
    weights = mass.sum(3,keepdim=True)
    return total*weights/weights.sum(1,keepdim=True).clamp_min(1.e-20)


def vehicle_group(logits,mass,mode):
    """Extra four-way supervision, while retaining the ordinary 17-way surface loss."""
    if (mode not in GROUPED or logits.ndim!=4 or logits.size(1)!=17 or
            mass.shape!=(len(logits),6,*logits.shape[-2:])):
        raise ValueError('Expected aligned six-member targets and a grouped loss')
    mass = mass.detach().float()
    if mode=='row':
        mass = row_control(mass)
    vehicle = logits[:,(3,4,10)].float()
    group = vehicle.logsumexp(1,keepdim=True)
    if mode in ('stop','row'):
        group = group.detach()
    elif mode=='tied':
        mean = vehicle.mean(1,keepdim=True)
        group = group.detach()+(mean-mean.detach())
    scores = torch.cat((logits[:,(2,6,7)].float(),group),1)
    target = torch.cat((mass[:,(0,3,4)],mass[:,(1,2,5)].sum(1,keepdim=True)),1)
    return -(target*scores.log_softmax(1)).sum(1).mean()


def loss(logits, city, surface, mode):
    """Return unscaled conditional CE averaged over every image cell.

    city is one (hard counts, soft probabilities) cache entry at double the
    prediction resolution. A masked cell contributes zero without changing
    the denominator. Wrong shifts only this extra term within a camera row.
    """
    if (mode not in MODES+GROUPED or logits.ndim != 4 or logits.size(1) != 17 or
            surface.shape != logits.shape or logits.device != surface.device or
            not isinstance(city, (tuple, list)) or len(city) != 2):
        raise ValueError('Expected aligned 17-class scores, surface and a Cityscapes cache pair')
    raw = city[0 if mode == 'hard' else 1]
    n, _, h, w = logits.shape
    if (raw is None or raw.shape != (n, 19, 2*h, 2*w) or
            not n or not h or not w or (mode == 'wrong' and w % 2)):
        raise ValueError('Misaligned teacher or invalid half-width shift')
    q = cs.distribution(raw.detach().to(logits.device, non_blocking=True))
    # Advanced indexing allocates a fresh target. Person and rider both
    # map to pedestrian. The remaining 12 teacher channels supply no mass.
    mass = q[:, _CITY]
    mass[:, 4].add_(q[:, 12])
    if mode in GROUPED:
        return vehicle_group(logits,mass,mode)
    if mode == 'wrong':
        mass = mass.roll(w//2, dims=3)
    elif mode == 'masked':
        mass = mass * (surface.detach().sum(1, keepdim=True) > 0)
    conditional = logits[:, MEMBERS].float().log_softmax(1)
    return -(mass*conditional).sum(1).mean()
