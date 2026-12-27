"""Compare real training gradients at the initial weights, with no train step.

For each chronologically stratified training observation, reuse the exact
same forward graph for all objectives. The shifted teacher preserves camera
marginals. Subtracting its gradient removes the auxiliary prediction term.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v205 as spec, train_causal_camera as driver

t = driver.train
BASE = ('visible', 'pair', 'depth', 'occ', 'temporal', 'other')
EXTRA = ('group', 'member', 'shift_group', 'shift_member')
NAMES = BASE+EXTRA+('total', 'region', 'shift', 'matched')
STAGES = ('layer3.0.conv1.weight', 'layer4.0.conv1.weight', 'fpn0.weight')


def samples(pack, data):
    per_scene = defaultdict(list)
    for index in sorted(data.ids):
        per_scene[pack['scenes'][index]].append(index)
    if len(per_scene) != 6:
        raise ValueError('Wrong scene count')
    return [(name, ids[len(ids)*n//4]) for name, ids in sorted(per_scene.items()) for n in (1, 3)]


def gram(grads):
    rows = []
    for block in zip(*grads):
        values = torch.stack([g.flatten() for g in block])
        dots = torch.zeros(len(grads), len(grads), dtype=torch.float64)
        for section in values.split(65536, dim=1):
            x = section.double()
            dots.addmm_(x, x.T)
        sums = torch.eye(len(grads), dtype=torch.float64)
        groups = torch.stack([sums[:6].sum(0), sums[6:8].sum(0), sums[8:10].sum(0),
                              sums[6:8].sum(0)-sums[8:10].sum(0)])
        w = torch.cat([sums, groups])
        all_dots = w@dots@w.T
        if not all_dots.isfinite().all() or all_dots.diag().min() <= 0:
            raise ValueError('Missing gradient or empty region')
        rows.append(all_dots.tolist())
    return rows


def window(model, data, idx):
    batch = data.batch([idx])
    bank = {}
    targets = torch.cat([data.maps[token] for token in batch['token']])
    original = model._losses

    def observed(inputs, truth, logits, dp, aux, previous):
        scores = aux['region205']
        losses = original(inputs, truth, logits, dp, aux, previous)
        bank.update({key: losses['loss_'+key] for key in BASE[:-1]})
        bank['other'] = losses['loss_ray']+losses['loss_pvg']
        bank['group'] = losses['loss_region_group']
        bank['member'] = losses['loss_region_member']
        bank['shift_group'], bank['shift_member'] = spec.region.objectives(scores, targets, 'shift')
        return losses

    with patch.object(model, '_losses', observed):
        result = model.train_step(batch)
    if (tuple(bank) != BASE+EXTRA or model.active_mask is not None
            or result['num_samples'] != 1 or not model.use_history):
        raise ValueError('Invalid measured objective')
    torch.testing.assert_close(sum(list(bank.values())[:8]), result['loss'])
    weights = dict(model.encoder.named_parameters())
    params = tuple(weights[k] for k in STAGES)
    grads = [torch.autograd.grad(loss, params, retain_graph=(i < len(bank)-1))
             for i, loss in enumerate(bank.values())]
    return dict(index=idx, objectives={k: float(v.detach()) for k, v in bank.items()},
                gram=gram(grads))


def summarize(rows):
    out = {}
    matrices = np.array([r['gram'] for r in rows])
    for s, stage in enumerate(STAGES):
        out[stage] = {}
        dots = matrices[:, s]
        sizes = np.sqrt(dots.diagonal(axis1=1, axis2=2))
        for obs in (*BASE[:-1], 'total', 'shift'):
            i = NAMES.index(obs)
            for aux in ('group', 'member', 'region', 'shift', 'matched'):
                j = NAMES.index(aux)
                if i == j:
                    continue
                cos = dots[:, i, j]/(sizes[:, i]*sizes[:, j])
                share = dots[:, i, j]/sizes[:, i]**2
                scenes = defaultdict(list)
                per_seed = defaultdict(list)
                for x, row in zip(cos, rows):
                    scenes[row['scene']].append(x)
                    per_seed[row['seed']].append(x)
                out[stage][obs+'__'+aux] = dict(
                    n=len(cos), mean=float(cos.mean()), positive=int((cos > 0).sum()),
                    scenes_positive=sum(int(np.mean(x) > 0) for x in scenes.values()),
                    per_seed=[float(np.mean(per_seed[k])) for k in sorted(per_seed)],
                    norm_ratio_median=float(np.median(sizes[:, j]/sizes[:, i])),
                    relative_dot_median=float(np.median(share)))
    return out


def run(args):
    if torch.cuda.is_available() or args.out.exists():
        raise ValueError('Use one clean CPU process')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = datetime.now(timezone.utc).isoformat()
    protocol, details = driver.identity('v205')
    pack, origins, data, _ = driver.base.load_data()
    driver.check_reference(origins, data)
    driver.base.attach_supervision(protocol, data, pack, details)
    obs = samples(pack, data)
    rows = []
    for seed in (0, 1):
        state = torch.Generator().manual_seed(631+seed).get_state()
        for scene, idx in obs:
            with patch.object(torch.nn.Module, 'cuda', lambda m: m):
                model = driver.base.student(protocol, 'region', seed, origins[seed], data)
            torch.set_rng_state(state)
            row = window(model, data, idx)
            state = torch.get_rng_state()
            rows.append(dict(seed=seed, scene=scene, **row))
            del model
            gc.collect()
            print(seed, scene, idx, 'windows', len(rows), flush=True)
    report = dict(start=start, end=datetime.now(timezone.utc).isoformat(), protocol=details,
                  probe=driver.digest(Path(__file__)), torch=str(torch.__version__), device='cpu',
                  threads=1, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  order=NAMES, stages=STAGES, rows=rows, summary=summarize(rows))
    with args.out.open('x') as stream:
        json.dump(report, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v205_alignment.json'))
    run(cli.parse_args())
