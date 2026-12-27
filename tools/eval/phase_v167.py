"""Check real FlashOcc mirror registration without downstream labels or fitting.

Measure native and mirrored-then-unflipped content at integer offsets. Compare
the *same* interior native queries at every offset. No online augmentation,
held-model selection, ground-truth scoring or weight updates.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src, capture_v154 as capture


STEPS = (-2, -1, 0, 1, 2)


def profile(x, depth=False):
    """x is [original, reflected] before undoing the spatial reflection."""
    src.check(x.ndim == 4 and x.shape[0] == 2 and x.shape[-1] > 4
              and bool(torch.isfinite(x).all()), 'Invalid features')
    if not depth:
        # Each channel and row is centered independently to suppress broad
        # channel offsets and horizon cues common to all horizontal positions.
        x = F.normalize(x-x.mean(dim=-1, keepdim=True), dim=1)
    else:
        torch.testing.assert_close(x.sum(1), torch.ones_like(x[:, 0]), atol=2.e-6, rtol=0)
        src.check(x.min() >= 0, 'Negative probability')
    a = x[0, :, :, 2:-2]
    b = x[1].flip(-1)
    result = []
    for shift in STEPS:
        y = b[..., 2+shift:2+shift+a.shape[-1]]
        if depth:
            sim = 1-.5*(a-y).abs().sum(0)
        else:
            sim = (a*y).sum(0)
        result.append(float(sim.mean()))
    return result


def probes(net, rgb):
    """One image and its reflection, no semantic or occupancy head."""
    x = torch.stack([rgb, rgb.flip(-1)])
    yield 'mean16', profile(F.avg_pool2d(x, 16, 16))
    yield 'sample16', profile(x[..., ::16, ::16])
    acts = {}

    def capture_hook(name):
        def read(_, args, out):
            acts[name] = out
        return read

    handles = [layer.register_forward_hook(capture_hook(name)) for name, layer in
               (('c3', net.layer2), ('c4', net.layer3), ('c5', net.layer4))]
    try:
        top = net.encode(x)
    finally:
        for h in handles:
            h.remove()
    src.check(tuple(top.shape) == (2, 256, 16, 44), 'Unexpected encoding shape')
    for name in ('c3', 'c4', 'c5'):
        yield name, profile(acts.pop(name))
    yield 'fpn', profile(top)
    logits = F.conv2d(top, net.depth_w[:88], net.depth_b[:88])
    yield 'depth', profile(torch.softmax(logits, dim=1), depth=True)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        for name in ('all', r['scene'], r['camera']):
            groups[name, r['tap']].append([r['s'+str(i)] for i in STEPS])
    totals = []
    for (name, layer), data in groups.items():
        scores = np.array(data)
        best = scores.argmax(1)
        totals.append(dict(subset=name, tap=layer, images=len(data),
                           best_mean=STEPS[scores.mean(0).argmax()],
                           **{'s'+str(k): float(v) for k, v in zip(STEPS, scores.mean(0))},
                           **{'wins'+str(k): int((best == j).sum()) for j, k in enumerate(STEPS)}))
    return totals


@torch.inference_mode()
def run(out):
    start = perf_counter()
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from tools.eval.eval_real_nuscenes_mini import FrozenFlashOccBackbone
    from tools.eval.rgb_archive import adapter
    names, tokens, anchors = src.chronology(src.RAW)
    _, records = capture.metadata(tokens)
    backbone = src.BASE/'student_backbone.npz'
    digest = src.sha(backbone)
    src.check(digest == src.read(src.ROOT/'v130_encoder.json')['export'], 'Unexpected source')
    net = FrozenFlashOccBackbone(backbone).eval()
    src.check(tuple(adapter.CAMERAS) == capture.CAMS, 'Wrong camera order')
    rows = []
    for scene in src.SIX:
        valid = [i for i in anchors if names[i] == scene]
        for i in (valid[0], valid[len(valid)//2], valid[-1]):
            batch = []
            for key in capture.CAMS:
                path = src.RAW/records[i][key][0]['filename']
                with Image.open(path) as im:
                    batch.append(np.asarray(im.convert('RGB').resize((704, 256), Image.BILINEAR)))
            images = adapter.normalize_views(torch.from_numpy(np.stack(batch)[None]), 'cpu')
            for key, rgb in zip(capture.CAMS, images):
                for tap, scores in probes(net, rgb):
                    row = dict(scene=scene, frame=i, camera=key, tap=tap,
                               best=STEPS[np.argmax(scores)])
                    row.update({'s'+str(k): v for k, v in zip(STEPS, scores)})
                    rows.append(row)
        print(scene, 'finished in', round(perf_counter()-start, 2), flush=True)
    summary = aggregate(rows)
    src.check(len(rows) == 6*3*6*7, 'Missing measurements')
    src.check(all(r['best'] == 0 and r['s0'] > .9999 for r in rows if r['tap'] == 'mean16'),
              'Mean-pooling control failed')
    src.check(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    info = dict(images=108, scenes=len(src.SIX), taps=7, source=digest, torch=str(torch.__version__),
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                seconds=perf_counter()-start, target_used=False)
    out.mkdir(parents=True, exist_ok=False)
    src.save(out/'observed.csv', rows)
    src.save(out/'summary.csv', summary)
    (out/'checks.json').write_text(json.dumps(info, indent=2)+'\n')
    for row in summary:
        if row['subset'] == 'all':
            print(row)
    print(info)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=src.ROOT/'v167_phase')
    run(cli.parse_args().out)
