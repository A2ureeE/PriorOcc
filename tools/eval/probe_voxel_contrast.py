"""Synthetic mechanism test. Four classes, deliberate ambiguity within columns.

Learn 17 scalars on a synthetic split, reuse the exact same logits, pixels and
geometry on a held-out split, then break only the height association.
"""
import importlib
import torch
import torch.nn.functional as F
from probe_tracks import Predictor  # noqa: F401 (standalone module loader)

contrast = importlib.import_module('_prior_probe.voxel_contrast')
CLASSES = (4, 7, 11, 13)


def scene(seed, cols=512):
    rng = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=rng)
    # One road or sidewalk and one car or pedestrian per column. Random
    # visibility and free voxels. Identical starting logits under all controls.
    gt = torch.stack((11 + 2 * (rand(cols) > .5), 4 + 3 * (rand(cols) > .5)), 1)
    logits = F.one_hot(gt, 18).float() * .2 + F.one_hot(gt.flip(1), 18).float() * .15
    logits += .8 * (rand(cols, 2, 18) - .5)
    logits[..., list(CLASSES)] += 2.
    free = rand(cols, 2) < .2
    logits[..., 17] += torch.where(free, 3., 1.)
    # Imperfect semantic predictions, including across-height swaps.
    obs = torch.where(rand(cols, 2) < .2, gt.flip(1), gt)
    q = F.one_hot(obs, 17).float() + .05 * rand(cols, 2, 17)
    q = q / q.sum(-1, keepdim=True)
    depth = torch.full((1, 8, 2, cols), .4 / 7)
    depth[:, 0] = .6
    points = torch.zeros(1, 1, 8, 2, cols, 3)
    points[..., 0] = torch.arange(cols) + .5
    points[..., 1] = .5
    points[..., 2] = torch.tensor([.5, 1.5])[:, None]
    grid = dict(x=[0, cols, 1], y=[0, 1, 1], z=[0, 2, 2])
    column = q.sum(1).T[None, :, None]

    def evidence(mode):
        seg = q.permute(2, 1, 0)[None]
        if mode == 'swapped':
            seg = seg.flip(2)
        elif mode == 'pooled':
            seg = seg.mean(2, keepdim=True).expand_as(seg)
        return contrast.height_contrast(points, depth, seg, column, grid, 2)
    return logits.view(1, cols, 1, 2, 18), gt.masked_fill(free, 17).view(1, cols, 1, 2), evidence


def main():
    torch.set_num_threads(2)
    gain = torch.zeros(17, requires_grad=True)
    for i in range(64):
        logits, gt, evidence = scene(73000 + i)
        refined = contrast.reclassify(logits, evidence('correct'), gain)
        loss = F.cross_entropy(refined.flatten(0, 3), gt.flatten())
        loss += .075 * contrast.semantic_overlap(refined, gt, torch.ones_like(gt))
        grad, = torch.autograd.grad(loss, gain)
        gain = (gain - grad).detach().requires_grad_()
    print('Toy classification only, 4-class mIoU, binary occupancy flips')
    with torch.no_grad():
        logits, gt, evidence = scene(97103, 4096)
        for mode in ('base', 'pooled', 'correct', 'swapped'):
            update = None if mode == 'base' else evidence(mode)
            pred = contrast.reclassify(logits, update, gain).argmax(-1)
            scores = []
            for c in CLASSES:
                a, b = pred == c, gt == c
                scores.append((a & b).sum() / (a | b).sum())
            flips = ((logits.argmax(-1) == 17) != (pred == 17)).sum()
            print(mode, round(100 * torch.stack(scores).mean().item(), 3), int(flips))


if __name__ == '__main__':
    main()
