"""Training-only audit of a single matched mini step and teacher-free restore."""
from argparse import ArgumentParser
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
from tools.eval import train_causal_camera as driver, protocol_v214 as spec
from tools.eval import oracle_v181 as balance, train_v196 as raster
from tools.eval.probe_v205 import digest, sha

train, transfer = driver.train, spec.transfer


@torch.no_grad()
def verify_points(data, tokens, sites, teacher, slot, arm):
    q, _, pixel, n, _, xyz = sites
    # Independent per-sample comparison, including all cameras, full-precision
    # arithmetic on stored logits, and direct indexing by XYZ rather than by slot.
    vol = data.teacher214.table.view(spec.SHAPE)
    ijk = ((xyz-xyz.new_tensor([-40., -40., -1.]))/.4).floor().long()
    sizes = []
    for j, token in enumerate(tokens):
        active = pixel//transfer.COUNT == j
        i = data.teacher214.index[token]
        direct = vol[i][tuple(ijk[active].T)].float().softmax(-1)
        local = torch.stack(torch.unravel_index(slot[active], (len(tokens), *spec.SHAPE[1:-1])), 1)
        if (not torch.equal(direct, teacher[active]) or not (local[:, 0] == j).all()
                or not torch.equal(local[:, 1:], ijk[active])):
            raise ValueError('Mixed samples or wrong voxel')
        sizes.append(int(active.sum()))
    diag = dict(sizes=sizes, pixel=digest(pixel), token=list(tokens), q=digest(q), slot=digest(slot),
                mass=digest(sites.mass), teacher=digest(teacher), depth=digest(sites.depth))
    if arm in ('paired', 'flat') and len(tokens) == 1:
        w = transfer.weights(sites)
        kernel = transfer.mix(q, teacher[:, :17], w, pixel, n, arm == 'flat')
        target, _ = transfer.project(kernel, q, w, pixel, n)
        total = sites.mass.double()[:, None]
        total = total/balance.summed(total, pixel, n)[pixel]
        base = q.double()/q.double().sum(-1, keepdim=True)
        fit, rounds = balance.rebalance(kernel.double(), balance.summed(base*total, pixel, n),
                                        total, pixel, n)
        tv = .5*(fit-target.double()).abs().sum(-1, keepdim=True)
        diag['ipf'] = dict(steps=rounds, mean_tv=float((tv*total).sum()/n), max_tv=float(tv.max()),
                           p99_tv=float(torch.quantile(tv, .99)))
    return diag


def deployment(model, result, seed, data, batch):
    """Strict state, one true AdamW update, and a synthetic marker validation only."""
    opt = torch.optim.AdamW([dict(params=module.parameters(), lr=lr)
                             for module, lr in ((model.spatial, 1.e-4), (model.head, 3.e-3),
                                                (model.encoder, 1.e-5))], weight_decay=1.e-4, fused=False)
    opt.step()
    opt.zero_grad(set_to_none=True)
    del opt
    state = model.state_dict()
    fresh = spec.Student(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    plain = spec.views.Student(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    for candidate in (fresh, plain):
        candidate.load_state_dict(state, strict=True)
    marker = dict(teacher=data.teacher_sha256, model=train.BASE_MODEL, mode=model.assignment_arm,
                  epochs=6, use_history=True, temporal_objective='independent', seed=seed,
                  details=dict(experiment='v214', protocol=spec.PROTOCOL, teacher_sha256=data.teacher_sha256),
                  training=[dict(epoch=i+1, **result['log_vars']) for i in range(6)])
    model.projector = None
    x = {key: batch[key] for key in train.ar.adapter.INPUT_KEYS}
    ids = []
    with torch.inference_mode(), patch.object(transfer.Archive, 'lookup', side_effect=AssertionError), \
            patch.object(spec, 'attach', side_effect=AssertionError):
        spec.restore(fresh, marker)
        for student in (model, fresh, plain):
            y, = student.eval()(return_loss=False, **x)
            pred = np.concatenate((y['occ_current'][None], y['occ_future']))
            if pred.shape != (5, 200, 200, 16) or y['sample_token'] != x['token'][0]:
                raise ValueError('Wrong exported sequence')
            ids.append([digest(torch.from_numpy(p)) for p in pred])
    if ids[1:] != ids[:1]*2:
        raise ValueError('Forecast changed on teacher-free export')
    return dict(forecasts=ids[0], compared=['trained', 'fresh v214', 'fresh v150'], entries=len(state),
                marker='synthetic validator test, one actual CPU AdamW update')


def trial(seed, origin, data, ids, arm):
    protocol = spec.views if arm == 'reflect' else spec
    with patch.object(torch.nn.Module, 'cuda', lambda module: module):
        model = driver.base.student(protocol, arm, seed, origin, data)
    if len(ids) > 1:
        model.encoder.requires_grad_(False)
    item = dict(arm=arm, seed=seed, ids=ids, encoder_backward=len(ids) == 1, frames=[],
                initial=sha(model.state_dict().items()), rng_config=digest(torch.get_rng_state()))
    frame, losses, lookup = model._frame, model._losses, data.teacher214.lookup

    def record(inputs, train):
        out = frame(inputs, train)
        item['frames'].append(dict(current=train, logits=digest(out[0]), depth=digest(out[1])))
        return out

    def read(tokens, sites):
        if 'points' in item or list(tokens) != batch['token']:
            raise ValueError('Repeated or unpaired teacher access')
        teacher, slot = lookup(tokens, sites)
        item['points'] = verify_points(data, tokens, sites, teacher, slot, arm)
        return teacher, slot

    def intercept(inputs, t, y, dp, aux, previous):
        sites = aux.get('sites214')
        values = losses(inputs, t, y, dp, aux, previous)
        if arm != 'reflect':
            sv, _, u, v, layer = aux['joint']
            args = dict(sv=sv, dp=dp, q=sites.q, u=u, v=v, gain=layer.j_scale, spatial=y)
            grads = torch.autograd.grad(values['loss_distill'], list(args.values()),
                                        retain_graph=True, allow_unused=True)
            expected = ({'u', 'v', 'gain'} if arm in ('paired', 'flat') else
                        {'u', 'v', 'gain', 'q', 'sv'} if arm == 'joint' else set(args))
            item['grads'] = {k: float(g.norm()) for k, g in zip(args, grads) if g is not None}
            if set(item['grads']) != expected or min(item['grads'].values()) <= 0.:
                raise ValueError(('Wrong gradient path', arm, item['grads']))
        return values

    batch = data.batch(ids)
    torch.manual_seed(631+seed)
    with patch.object(model, '_frame', record), patch.object(model, '_losses', intercept), \
            patch.object(data.teacher214, 'lookup', read):
        result = model.train_step(batch)
        result['loss'].backward()
    spec.check(model)
    norms = train.norms(model)
    if (min(norms[int(len(ids) > 1):]) <= 0 or model.active_mask is not None
            or result['num_samples'] != len(ids) or ('points' in item) != (arm != 'reflect')
            or [r['current'] for r in item['frames']] != [False, True]):
        raise ValueError('Missing history, partial step, or teacher misuse')
    item.update(log=result['log_vars'], norms=norms, rng_final=digest(torch.get_rng_state()),
                grad_sha=sha((k, p.grad) for k, p in model.named_parameters()))
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    item['total_norm'] = float(total)
    print(len(ids), seed, arm, item['log'].get('loss_distill'), item.get('grads'), flush=True)
    if len(ids) == 1 and arm == 'paired' and seed == 0:
        item['deployment'] = deployment(model, result, seed, data, batch)
    return item


def compare(rows):
    base = rows[0]
    for row in rows[1:]:
        if any(row[k] != base[k] for k in ('initial', 'frames', 'ids', 'seed', 'rng_config', 'rng_final')):
            raise ValueError('Original weights, outputs, or draws changed')
        if any(row['log'][k] != v for k, v in base['log'].items() if k != 'loss'):
            raise ValueError('Changed a standard loss')
        if abs(row['log']['loss']-base['log']['loss']-row['log']['loss_distill']) > 3.e-6:
            raise ValueError('Unexpected added supervision')
        if any(row['points'][k] != v for k, v in rows[1]['points'].items() if k != 'ipf'):
            raise ValueError('Different active support')
    if len({r['grad_sha'] for r in rows}) != len(rows):
        raise ValueError('Inactive arm')


def main(args):
    if args.out.exists() or torch.cuda.is_available():
        raise ValueError('New CPU-only audit output required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = datetime.now(timezone.utc).isoformat()
    protocol, details = driver.identity('v214')
    pack, source, data, _ = driver.base.load_data()
    driver.check_reference(source, data)
    if args.cubic:
        data = spec.cam.Windows(pack, 'train', 'cubic_bgr')
        raster.check_inputs(data, pack, 'train', 'cubic_bgr', data.input_sha)
        details['input_sha'] = data.input_sha
    driver.base.attach_supervision(protocol, data, pack, details)
    rows = []
    for seed in args.seeds:
        block = []
        ids = train.batches(data.ids, seed, 0)[0][:args.batch]
        for arm in ('reflect', *spec.ARMS):
            block.append(trial(seed, source[seed], data, ids, arm))
            gc.collect()
        compare(block)
        rows.extend(block)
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
    cli.add_argument('--cubic', action='store_true')
    cli.add_argument('--out', type=Path, required=True)
    main(cli.parse_args())
