"""Fixed-size CPU comparison of residual field generation, excluding the FPN."""
import importlib
import statistics
import time

import torch
from probe_tracks import Predictor


@torch.no_grad()
def main():
    torch.manual_seed(401)
    torch.set_num_threads(2)
    bev = torch.randn(1, 256, 200, 200)
    context = torch.randn(1, 512, 100, 100)
    key, past = torch.rand(2, 1, 17, 200, 200)
    temporal = torch.randn(1, 20, 200, 200)
    heads = [Predictor(steps=4, hidden=h, step_seconds=.5, semantic_context=bool(i)).eval()
             for i, h in enumerate((58, 48))]
    for name, head in zip(('P0', 'Next'), heads):
        layers = [head.trunk[i] for i in (0, 4, 7)] + [head.expand]
        areas = [100**2 if head.semantic_context else 200**2, 100**2, 100**2, 4*200**2]
        macs = sum(area * layer.weight.numel() for area, layer in zip(areas, layers))
        elements = areas[0] * layers[0].in_channels
        print(name, 'params', sum(v.numel() for v in head.parameters()),
              'conv MACs', macs, 'concat MiB', round(elements * 4 / 2**20, 2))
    transport = importlib.import_module('_prior_probe.semantic_history').SemanticTransport(
        [.5, 1., 1.5, 2.], .4)
    n = sum(v.numel() for v in transport.parameters())
    order = torch.nn.Conv2d(64, 17, 1)
    bev_adapter = torch.nn.Conv2d(17, 64, 1, bias=False)
    layers = (transport, order, bev_adapter, heads[1])
    print('Next transport', n, 'height gains', 17, 'semantic lifts',
          sum(v.numel() for layer in (order, bev_adapter) for v in layer.parameters()),
          'combined with residual', 17 + sum(v.numel() for layer in layers for v in layer.parameters()))
    data = [[], []]
    for i in range(40):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            fields = heads[j]._fields(bev, key, past, (context, temporal))
            ms = (time.perf_counter() - start) * 1000
            assert fields.shape == (1, 72, 100, 100)
            if i >= 8:
                data[j].append(ms)
    print('CPU, 2 threads. Fields only, excluding expand/warp, 32 samples, ms median')
    for name, samples in zip(('P0', 'Next'), data):
        print(name, round(statistics.median(samples), 3))


if __name__ == '__main__':
    main()
