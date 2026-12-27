"""Predict training-only distributions for image rows and four-cell strips.

The group and member terms form an exact chain rule for cross-entropy with a
19-class teacher. All nine groups keep their full mass, including the last
miscellaneous group. There is no mapping to the student's occupancy classes.
"""
import torch
from torch import nn
import torch.nn.functional as F


# Same partition as v201. Omit logits with identically unit conditional
# probability, retaining a separate member distribution for every other group.
GROUPS = ((13, 14, 15), (11, 12), (17, 18), (0,), (1,), (9,),
          (2, 3, 4), (8,), (5, 6, 7, 10, 16))
MEMBERS = tuple(g for g in GROUPS if len(g) > 1)
WIDTH = len(GROUPS)+sum(map(len, MEMBERS))
MODES = ('blank', 'region', 'group', 'shift')


class RegionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
            for c in (256, 256, 512))
        self.read = nn.Conv2d(96, WIDTH, 1)

    def forward(self, top, fine, coarse):
        if (top.ndim != 4 or top.shape[1:] != (256, 16, 44) or len(top) % 6
                or fine.shape != (len(top), 256, 32, 88)
                or coarse.shape != (len(top), 512, 16, 44)):
            raise ValueError('Need three aligned levels for each of six image views')
        levels = (top, F.avg_pool2d(fine, 2), coarse)
        features = torch.cat([block(x) for block, x in zip(self.blocks, levels)], 1)
        return self.read(features)


def tiles(teacher):
    """Normalize FP16 cache rounding before pooling native Cityscapes mass."""
    if teacher.shape != (6, 19, 32, 88) or teacher.requires_grad:
        raise ValueError('Need one complete detached camera sample')
    q = teacher.float()
    mass = q.sum(1, keepdim=True)
    if not torch.isfinite(q).all() or q.min() < 0 or mass.min() <= 0:
        raise ValueError('Invalid teacher mass')
    return F.avg_pool2d(q/mass, (2, 8))


def assigned(target, mode):
    if (mode not in MODES[1:] or target.ndim != 4 or target.shape[1:] != (19, 16, 11)
            or not len(target) or len(target) % 6 or target.requires_grad):
        raise ValueError('Missing or mismatched regional teacher')
    # Shift half the image vertically so both the rows and tiles move together.
    # The sum per category and camera stays fixed. No camera or time mixing.
    return target.roll(8, dims=2) if mode == 'shift' else target


def decomposition(scores, q):
    """Cross-entropy of the teacher mass and conditional member frequencies."""
    coarse, *within = scores.split([len(GROUPS), *map(len, MEMBERS)], dim=1)
    parts = [q[:, g] for g in GROUPS]
    mass = torch.stack([p.sum(1) for p in parts], 1)
    group = -(mass*F.log_softmax(coarse, dim=1)).sum(1).mean()
    active = [p for p in parts if p.size(1) > 1]
    fine = -sum((p*F.log_softmax(z, dim=1)).sum(1).mean()
                for p, z in zip(active, within))
    return group, fine


def objectives(raw, target, mode):
    """Use one classifier for both scales, with half the weight at each scale."""
    if (mode not in MODES or raw.ndim != 4 or raw.shape[1:] != (WIDTH, 16, 44)
            or not len(raw) or len(raw) % 6):
        raise ValueError('Expected six views per image batch')
    scores = raw.float()
    if mode == 'blank':
        if target is not None:
            raise ValueError('Blank receives no teacher')
        zero = scores.sum()*0.
        return zero, zero
    if target is None or len(target) != len(raw) or target.device != raw.device:
        raise ValueError('Incomplete target batch')
    q = assigned(target, mode)
    z = F.avg_pool2d(scores, (1, 4))
    group, fine = decomposition(z, q)
    row, row_fine = decomposition(z.mean(-1, keepdim=True), q.mean(-1, keepdim=True))
    return .125*(group+row), (.125 if mode != 'group' else 0.)*(fine+row_fine)
