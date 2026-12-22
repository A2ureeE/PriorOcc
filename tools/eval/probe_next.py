"""One CPU mechanism study. No camera backbone, server or private data.

The residual correction stays zero and current occupancy is fixed. Only
the shared association and trajectory module is trained on toy forecasts.
"""
import argparse
import copy
import importlib
import torch
import torch.nn.functional as F
from probe_tracks import Predictor, scene

history = importlib.import_module('_prior_probe.semantic_history')
tracks = importlib.import_module('_prior_probe.semantic_tracks')
supervision = importlib.import_module('_prior_probe.prior_supervision')
TIMES = (.5, 1., 1.5, 2.)
VRU = (2, 6, 7)


def sample(seed, regime, vru=True):
    args, targets = scene(seed, 4, regime, times=TIMES, vru=vru)
    bev, current, priors, *geometry = args
    priors = [p / p.sum(1, keepdim=True).clamp_min(1.) for p in priors]
    # Class-blind observations with independent noise. No target features.
    rng = torch.Generator().manual_seed(seed + 100000000)
    features = [p.sum(1, keepdim=True) + .04 * torch.randn(
        p.shape[0], 64, *p.shape[-2:], generator=rng) for p in priors]
    return (bev, current, priors, *geometry), features, targets


def fit(module, steps):
    # Use the project's class-balanced transport objective, not true flow.
    ids = tuple(range(17))
    regime = ('mixed', 'crowded', 'slow', 'stopped', 'brake', 'occluded')
    momentum = [torch.zeros_like(p) for p in module.parameters()]
    for i in range(steps):
        args, features, targets = sample(170000 + i, regime[i % len(regime)], i % 5 != 0)
        priors = args[2]
        b, _, h, w = priors[0].shape
        ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), priors[0].shape,
                              align_corners=False)
        grids = ident[:, None].expand(-1, 4, -1, -1, -1)
        m = module(features, priors)
        offsets = tracks.destination_offsets(priors, grids, .4, step_seconds=.5, matches=m)
        mask = torch.ones_like(targets[0], dtype=torch.bool)
        columns, _ = supervision.mobile_columns(args[1].argmax(-1), mask, ids)
        present = columns.bool().flatten(2).any(-1)
        loss = 0.
        for k, target in enumerate(targets):
            grid = ident[:, None] + offsets[:, k]
            grid = torch.where((grid.abs() > 1).any(-1, keepdim=True), ident[:, None], grid)
            loss += supervision.transport_loss(priors[0], grid, target, mask, present, ids) / 4
        module.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 5.)
        if not torch.isfinite(norm):
            raise FloatingPointError('Non-finite gradients in learned motion')
        # Standalone CPU SGD, independent of the server training recipe.
        with torch.no_grad():
            for param, buffer in zip(module.parameters(), momentum):
                if param.grad is not None:
                    buffer.mul_(.9).add_(param.grad)
                    param.add_(buffer, alpha=-.01)


@torch.no_grad()
def evaluate(models, seed, batches, regime):
    head = Predictor(channels=9, output_channels=36, hidden=16, steps=4,
                     step_seconds=.5, damped=True, track_gain=1.).eval()
    counts = torch.zeros(5, 4, 3, 2)
    for i in range(batches):
        args, features, targets = sample(seed + i, regime)
        for j, module in enumerate((None, None, *models, models[-1])):
            priors = args[2]
            if j == 4:
                # Change only past identities. Preserve image features, current
                # scores, motion, geometry and the set of peaks in each frame.
                ids = list(range(17))
                ids[2], ids[6], ids[7] = 6, 7, 2
                priors = [priors[0], *(p[:, ids] for p in priors[1:])]
            match = None if module is None else module(features, priors)
            forecasts = [args[1]]*4 if not j else head(*args, matches=match)
            for k, logits in enumerate(forecasts):
                pred = logits.argmax(-1)
                for c, label in enumerate(VRU):
                    a, b = pred == label, targets[k] == label
                    counts[j, k, c, 0] += (a & b).sum()
                    counts[j, k, c, 1] += (a | b).sum()
    scores = counts[..., 0] * 100 / counts[..., 1].clamp_min(1)
    for name, score in zip(('copy', 'old_track', 'init', 'learned', 'wrong_ids'), scores):
        print(f'{regime:9s} {name:10s}', *(f'{v:.2f}' for v in score.mean(-1)), '|',
              *(f'{v:.2f}' for v in score[[1, 3]].flatten()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=50103000)
    parser.add_argument('--batches', type=int, default=24)
    parser.add_argument('--steps', type=int, default=60)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    initial = history.SemanticTransport(TIMES, .4)
    trained = copy.deepcopy(initial)
    print('Toy only. Train steps', args.steps, 'Test seed', args.seed,
          'samples per regime', args.batches * 4, flush=True)
    fit(trained, args.steps)
    print('Regime / method / mean VRU IoU (.5/1/1.5/2s) | bike moto ped (1s) bike moto ped (2s)')
    for mode in ('mixed', 'crowded', 'slow', 'stopped', 'brake', 'occluded', 'reverse'):
        evaluate((initial, trained), args.seed, args.batches, mode)
