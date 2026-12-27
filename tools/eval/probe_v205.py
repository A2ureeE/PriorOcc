"""CPU gate for the regional training experiment. No test scenes or CUDA."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import train_causal_camera as driver, protocol_v205 as spec
from tools.eval.probe_v166 import digest

train = driver.train
AUX = 'head.region205.'


def sha(items):
    h = hashlib.sha256()
    for name, value in items:
        h.update(name.encode())
        h.update((digest(value) if value is not None else 'none').encode())
    return h.hexdigest()


def deployment(model, batch):
    """Exercise strict RGB-only export after a nontrivial step, using no teacher."""
    groups = [dict(params=layer.parameters(), lr=lr)
              for layer, lr in [(model.spatial, 1.e-4), (model.head, 3.e-3), (model.encoder, 1.e-5)]]
    original = sha(model.state_dict().items())
    optimizer = torch.optim.AdamW(groups, weight_decay=1.e-4, fused=False)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    state = model.state_dict()
    if sha(state.items()) == original or any('region205' in k for k in (*state, *state._metadata)):
        raise ValueError('Static or training-only tensors in export')
    new = spec.Student(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    new.load_state_dict(state, strict=True)
    plain = spec.views.Student(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    plain.load_state_dict(state, strict=True)
    if hasattr(new.head, 'region205') or hasattr(plain.head, 'region205'):
        raise ValueError('Unwanted head after restore')
    model.projector = None
    x = {key: batch[key] for key in train.ar.adapter.INPUT_KEYS}
    outs = []
    with torch.inference_mode(), patch.object(spec.city, 'load', side_effect=AssertionError):
        for candidate in (model, new, plain):
            y, = candidate.eval()(return_loss=False, **x)
            if y['sample_token'] != batch['token'][0]:
                raise ValueError('Wrong restored observation')
            pred = np.concatenate((y['occ_current'][None], y['occ_future']))
            if pred.shape != (5, 200, 200, 16):
                raise ValueError('Wrong prediction layout')
            outs.append([digest(torch.from_numpy(p)) for p in pred])
    if outs[1:] != outs[:1]*2:
        raise ValueError('Changed current or future predictions after export')
    return dict(step='one unfused CPU AdamW update', forecasts=outs[0],
                compared=['configured', 'fresh v205', 'fresh v150'], entries=len(state))


def trial(seed, origin, data, ids, arm):
    protocol = spec.views if arm == 'reflect' else spec
    with patch.object(torch.nn.Module, 'cuda', lambda module: module):
        model = driver.base.student(protocol, arm, seed, origin, data)
    if len(ids) > 1:
        model.encoder.requires_grad_(False)
    params = dict(model.named_parameters())
    extra = {k: p for k, p in params.items() if k.startswith(AUX)}
    if (bool(extra) == (arm == 'reflect') or not set(extra.values()).issubset(model.head.parameters())
            or any('region205' in k for k in model.state_dict())):
        raise ValueError('Incorrect training-only parameter group')
    item = dict(arm=arm, seed=seed, ids=ids, encoder_backward=len(ids) == 1,
                initial=sha(model.state_dict().items()), rng_config=digest(torch.get_rng_state()),
                aux_initial=sha(extra.items()), aux_parameters=sum(p.numel() for p in extra.values()),
                frames=[])
    frame = model._frame

    def record(inputs, train):
        out = frame(inputs, train)
        item['frames'].append(dict(current=train, logits=digest(out[0]), depth=digest(out[1])))
        return out

    class Audit(dict):
        def __getitem__(self, key):
            tokens.append(key)
            return super().__getitem__(key)

    tokens = []
    batch = data.batch(ids)
    torch.manual_seed(631+seed)
    with patch.object(data, 'maps', Audit(data.maps)), patch.object(model, '_frame', record):
        result = model.train_step(batch)
        result['loss'].backward()
    if (tokens != (batch['token'] if arm not in ('blank', 'reflect') else [])
            or model.active_mask is not None or result['num_samples'] != len(ids)
            or [row['current'] for row in item['frames']] != [False, True]):
        raise ValueError('Wrong teacher access, mask, or history')
    norms = train.norms(model)
    if (min(norms[int(len(ids) > 1):]) <= 0 or any(
            p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
            for p in params.values())):
        raise ValueError('Invalid branch gradient')
    grad = {k: p.grad for k, p in params.items()}
    item.update(log=result['log_vars'], norms=norms, rng_final=digest(torch.get_rng_state()),
                teacher_lookups=tokens, encoder=sha((k, g) for k, g in grad.items() if k.startswith('encoder.')),
                existing_heads=sha((k, g) for k, g in grad.items() if not k.startswith(('encoder.', AUX))),
                auxiliary=sha((k, grad[k]) for k in extra),
                aux_norm=sum(float(grad[k].square().sum()) for k in extra)**.5)
    if extra:
        read = model.head.region205.read.weight.grad
        item['read_gradients'] = [float(g.norm()) for g in read.split(
            [len(spec.region.GROUPS), *map(len, spec.region.MEMBERS)])]
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    item['total_norm'] = float(total)
    item['clip_scale'] = min(1., 5./(float(total)+1.e-6))
    if len(ids) == 1 and arm == 'region' and seed == 0:
        item['deployment'] = deployment(model, batch)
    print(len(ids), seed, arm, item['aux_norm'], item['total_norm'], flush=True)
    return item


def compare(block):
    base = block['reflect']
    for arm, row in block.items():
        if any(row[key] != base[key] for key in ('ids', 'seed', 'rng_config', 'rng_final', 'initial',
                                                  'existing_heads', 'frames')):
            raise ValueError('Changed input, weights, non-encoder gradient, or random draw')
        if any(row['log'][k] != v for k, v in base['log'].items() if k != 'loss'):
            raise ValueError('Changed a standard loss')
        if arm == 'reflect':
            continue
        if (row['aux_initial'] != block['blank']['aux_initial']
                or row['aux_parameters'] != block['blank']['aux_parameters']
                or (row['aux_norm'] > 0) != (arm != 'blank')
                or (row['encoder'] != base['encoder']) != (row['encoder_backward'] and arm != 'blank')
                or any((g > 0) != (arm in ('region', 'shift')) for g in row['read_gradients'][1:])):
            raise ValueError('Wrong auxiliary or encoder gradient')
        expected = base['log']['loss']+row['log']['loss_region_group']+row['log']['loss_region_member']
        if abs(expected-row['log']['loss']) > 3.e-6:
            raise ValueError('Difference beyond the regional loss')
    if (block['region']['log']['loss_region_group'] != block['group']['log']['loss_region_group']
            or len({row['auxiliary'] for row in block.values()}) != len(block)):
        raise ValueError('Inconsistent group log score or inactive controls')


def run(args):
    if args.out.exists() or torch.cuda.is_available():
        raise ValueError('Require a new CPU-only audit path')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = datetime.now(timezone.utc).isoformat()
    protocol, details = driver.identity('v205')
    pack, source, data, _ = driver.base.load_data()
    driver.check_reference(source, data)
    driver.base.attach_supervision(protocol, data, pack, details)
    rows = []
    for seed in args.seeds:
        block = {}
        ids = train.batches(data.ids, seed, 0)[0][:args.batch]
        for arm in ('reflect', *spec.ARMS):
            block[arm] = trial(seed, source[seed], data, ids, arm)
            gc.collect()
        compare(block)
        rows.extend(block.values())
    report = dict(start=start, end=datetime.now(timezone.utc).isoformat(), argv=sys.argv, protocol=details,
                  probe=driver.digest(Path(__file__)), torch=str(torch.__version__), device='cpu', threads=1,
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--batch', type=int, choices=(1, 4), default=1)
    cli.add_argument('--seeds', type=int, nargs='+', choices=(0, 1), default=[0, 1])
    cli.add_argument('--out', type=Path, required=True)
    run(cli.parse_args())
