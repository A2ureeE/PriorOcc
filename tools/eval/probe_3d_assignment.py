"""Controlled patch experiment. Synthetic features, no images or benchmark IoU."""
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F


math = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           'projects/mmdet3d_plugin/models/model_utils/ray_coupling.py'))


def generate(n, rng, codebook):
    # Two classes are present. Their marginal is known, their order is
    # encoded by a noisy latent visual cue. Targets are never model inputs.
    a = torch.randint(17, (n,), generator=rng)
    b = (a + torch.randint(1, 17, (n,), generator=rng)) % 17
    pair = torch.stack((a, b), 1)
    feature = codebook[a] - codebook[b] + torch.randn(n, 64, generator=rng)
    q = torch.full((n, 17), -10.)
    q.scatter_(1, pair, torch.randn(n, 2, generator=rng) * .25)
    p = torch.full((n, 2, 1, 1), .5)
    return feature[:, :, None, None], p, q[:, :, None, None], pair


def forecast(layer, x, p, seg, sign):
    order = layer(x) * sign
    assignment = math['couple'](p, seg.softmax(1), order)
    scores = []
    for d in range(2):
        bins = torch.full((len(x),), d)
        z = math['conditional_logits'](seg, assignment, bins)
        scores.append(z.flatten(1))
    return torch.stack(scores, dim=1)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    train = torch.Generator().manual_seed(173)
    book = F.normalize(torch.randn(17, 64, generator=train), dim=1)
    layer = torch.nn.Conv2d(64, 17, 1)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    for _ in range(80):
        x, p, seg, target = generate(128, train, book)
        y = forecast(layer, x, p, seg, 1.)
        true = y.gather(2, target[..., None]).sum(1)
        swapped = y.gather(2, target.flip(1)[..., None]).sum(1)
        loss = F.softplus(swapped - true).mean()
        layer.zero_grad()
        loss.backward()
        with torch.no_grad():
            for param in layer.parameters():
                param.add_(param.grad, alpha=-.4)

    x, p, seg, y = generate(4096, torch.Generator().manual_seed(901), book)
    print('Synthetic only. 4096 independent held-out patches. Ties receive half credit.')
    with torch.no_grad():
        for mode, sign in [('independent', 0.), ('learned', 1.), ('reverse', -1.)]:
            scores = forecast(layer, x, p, seg, sign)
            true = scores.gather(2, y[..., None]).sum(1)
            alt = scores.gather(2, y.flip(1)[..., None]).sum(1)
            accuracy = ((true > alt).float() + .5 * (true == alt)).mean()
            endpoint = (scores.argmax(2) == y).float().mean()
            semantic = (scores.softmax(-1) * p.flatten(2)).sum(1)
            error = (semantic - seg.flatten(1).softmax(-1)).abs().max()
            print(f'{mode}: order={100*accuracy:.2f}% endpoint={100*endpoint:.2f}% '
                  f'max marginal error={error:.2g}')
            assert error < 1e-5


if __name__ == '__main__':
    main()
