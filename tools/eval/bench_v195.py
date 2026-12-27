"""Alternate matched v150 B4 CUDA steps from a single reference trajectory."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v195 as policy, train_matched_student as base, student_run_v175 as run
from tools.eval.export_rgb_windows import digest

train = base.train
FULL = policy.ARMS[0]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(ids, seed, warmup, steps, include_none):
    require(seed in (0, 1) and warmup > 0 and steps > 1, 'Expected a warmup and multiple paired steps')
    batches = train.batches(list(ids), seed, 0)
    require(warmup+steps <= len(batches) and len(batches[warmup+steps-1]) == 4,
            'Use only complete B4 batches from the first epoch')
    modes = policy.ARMS if include_none else policy.ARMS[:2]
    orders = list(permutations(modes))
    return [(batch, orders[(i if i < warmup else i-warmup) % len(orders)])
            for i, batch in enumerate(batches[:warmup+steps])]


def host(value):
    if torch.is_tensor(value):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, dict):
        return {k: host(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(host(v) for v in value)
    return value


def snapshot(core, opt, scheduler, cuda):
    """Never retain a second model or optimizer on the GPU."""
    require(core.active_mask is None, 'Capture only at a complete optimizer boundary')
    return dict(model=host(core.state_dict()), optimizer=host(opt.state_dict()),
                schedule=host(scheduler.state_dict()), visits=dict(core.visits),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None)


def restore(record, core, opt, scheduler):
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    core.load_state_dict(record['model'], strict=True)
    # CUDA fused moments are moved back to the parameter device. CPU-only
    # tests need independent storage or the next step could mutate the record.
    state = record['optimizer']
    opt.load_state_dict(state if record['cuda'] is not None else deepcopy(state))
    scheduler.load_state_dict(deepcopy(record['schedule']))
    core.visits = dict(record['visits'])
    torch.set_rng_state(record['cpu'])
    if record['cuda'] is not None:
        torch.cuda.set_rng_state(record['cuda'])


def select(core, tag):
    require(tag in policy.ARMS and core.active_mask is None and core.mirrored and core.use_history,
            'Invalid replay switch')
    core.arm = tag
    core.checkpointing = tag == FULL


def rng_digest():
    h = sha256()
    h.update(torch.get_rng_state().numpy())
    h.update(torch.cuda.get_rng_state().numpy())
    return h.hexdigest()


def cuda_step(core, opt, scheduler, batch, first):
    opt.zero_grad(set_to_none=True)
    params = [x for x in core.parameters() if x.requires_grad]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mib = torch.cuda.memory_allocated()/2**20
    base_reserved = torch.cuda.memory_reserved()/2**20
    start = perf_counter()
    result = core.train_step(batch)
    result['loss'].backward()
    gradients = train.norms(core) if first else None
    norm = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
    opt.step()
    scheduler.step()
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20
    reserved = torch.cuda.max_memory_reserved()/2**20
    require(result['num_samples'] == 4 and np.isfinite(list(result['log_vars'].values())).all(),
            'Incomplete or nonfinite training step')
    if gradients is not None:
        require(min(gradients) > 0 and np.isfinite(gradients).all(), 'Disconnected gradient')
    return dict(seconds=seconds, start_allocated_MiB=base_mib, peak_allocated_MiB=peak,
                start_reserved_MiB=base_reserved, peak_reserved_MiB=reserved, losses=result['log_vars'],
                norm=float(norm), first_branch_norms=gradients, rng=rng_digest())


def paired(core, opt, scheduler, batch, tags, first, *, cuda=True, step=cuda_step):
    """Every arm sees exactly the same pre-update state. Only full advances time."""
    require(len(tags) == len(set(tags)) and FULL in tags, 'Expected a single reference update')
    original = snapshot(core, opt, scheduler, cuda)
    canonical, rows = None, {}
    for i, tag in enumerate(tags):
        if i:
            restore(original, core, opt, scheduler)
        select(core, tag)
        rows[tag] = step(core, opt, scheduler, batch, first)
        require(scheduler.last_epoch == original['schedule']['last_epoch']+1 and
                core.active_mask is None and len(core.visits) == len(original['visits'])+4 and
                all(core.visits.get(t) == 1 for t in batch['token']), 'Lost, repeated or partial B4 step')
        if tag == FULL and i+1 < len(tags):
            canonical = snapshot(core, opt, scheduler, cuda)
    if canonical is not None:
        restore(canonical, core, opt, scheduler)
    select(core, FULL)
    require(len({r['rng'] for r in rows.values()}) == 1, 'Sampling or checkpoint RNG replay diverged')
    return rows


def summarize(records):
    measured = [r for r in records if not r['warmup']]
    require(len(measured) > 1, 'Need multiple measured steps')
    tags = set(measured[0]['order'])
    require(FULL in tags and len(tags) >= 2 and all(
        tags == set(r['arms']) == set(r['order']) and len(r['order']) == len(tags) for r in measured),
        'Unpaired benchmark')
    ref = [r['arms'][FULL] for r in measured]
    seconds = np.array([r['seconds'] for r in ref])
    summary = {}
    for tag in sorted(tags):
        rows = [r['arms'][tag] for r in measured]
        times = np.array([r['seconds'] for r in rows])
        require(np.isfinite(times).all() and times.min() > 0, 'Invalid timing')
        loss_keys = set(ref[0]['losses'])
        require(all(set(r['losses']) == loss_keys for r in rows), 'Loss set changed')
        summary[tag] = dict(steps=len(rows), windows=4*len(rows), wall_s=float(times.sum()),
            median_ms=float(np.median(times)*1000), p90_ms=float(np.percentile(times, 90)*1000),
            windows_s=4/float(times.mean()), speedup=float(seconds.sum()/times.sum()),
            faster_pairs=int((times < seconds).sum()), median_paired_ms_saved=float(np.median(seconds-times)*1.e3),
            peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in rows),
            peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in rows),
            losses={k: float(np.mean([r['losses'][k] for r in rows])) for k in loss_keys},
            max_loss_delta={k: max(abs(x['losses'][k]-y['losses'][k]) for x, y in zip(rows, ref))
                            for k in loss_keys},
            max_norm_delta=max(abs(x['norm']-y['norm']) for x, y in zip(rows, ref)))
    return summary



def benchmark(args):
    require(args.check or (args.out is not None and not args.out.exists()), 'Use a fresh --out report file')
    torch.set_num_threads(1)
    pack, origin, data, _ = base.load_data()
    del pack
    base.verify_reference('v166', origin, data)
    seed = args.seed
    order = plan(data.ids, seed, args.warmup, args.steps, args.include_none)
    inputs = []
    for batch_ids, tags in order:
        tokens = [data.rows[i]['token'] for i in batch_ids]
        require(len(set(tokens)) == 4 and all(t in data.depth for t in tokens), 'Unverified training batch')
        inputs.append(tokens)
    require(len(set(t for tokens in inputs for t in tokens)) == 4*len(order), 'Repeated B4 anchor')
    first = data.batch(order[0][0])
    require(first['token'] == inputs[0] and first['rgb'].shape == (4, 2, 6, 256, 704, 3)
            and first['gt'].shape == (4, 5, 200, 200, 16) and first['image_valid'].all()
            and data.foreground is None, 'Expected complete unmodified RGB windows')
    del first
    print('Verified v150/reflect', len(data.ids), 'training anchors,', len(order),
          'B4 steps per arm', order[0][1], flush=True)
    if args.check:
        return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA required')
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    net = base.student(policy, FULL, seed, origin[seed], data)
    opt = torch.optim.AdamW(run.groups(net), weight_decay=1.e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6*len(train.batches(data.ids, seed, 0)))
    torch.manual_seed(631+seed)
    modules = (base, train, train.ar, train.ar.core, train.ar.adapter, train.b, policy, policy.views, run)
    provenance = {Path(m.__file__).name: digest(Path(m.__file__)) for m in modules}
    provenance[Path(__file__).name] = digest(Path(__file__))
    report = dict(protocol='v195', model=train.BASE_MODEL, batch=4, samples=train.SAMPLES, views=48,
        seed=seed, warmup=args.warmup, steps=args.steps, gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        code=provenance, windows=digest(train.ar.MANIFEST), backbone=digest(train.ar.BACKBONE),
        spatial=digest(origin[seed][0]), route=digest(origin[seed][1]), records=[],
        timing='synchronized wall from train_step through backward, clipping, fused AdamW and scheduler',
        excluded='archive stacking, zero_grad, CPU state snapshots/restore, logging and evaluation',
        memory='allocated peak per arm per step. Reserved memory shares a warm allocator across arms')
    try:
        for i, (ids, tags) in enumerate(order):
            batch = data.batch(ids)
            require(batch['token'] == inputs[i], 'Changed camera order')
            arms = paired(net, opt, sched, batch, tags, i == 0)
            report['records'].append(dict(step=i+1, warmup=i < args.warmup, global_ids=ids,
                                          tokens=inputs[i], order=tags, arms=arms))
            print('warmup' if i < args.warmup else 'paired', i+1,
                  {k: (round(v['seconds']*1000, 2), round(v['peak_allocated_MiB'], 1),
                       round(v['losses']['loss'], 6)) for k, v in arms.items()}, flush=True)
            del batch
    except torch.cuda.OutOfMemoryError:
        report.update(status='cuda_oom', failed_step=i+1, failed_arm=net.arm)
        with args.out.open('xb') as file:
            file.write(run.encode(report))
        raise
    report.update(status='complete', summary=summarize(report['records']))
    with args.out.open('xb') as file:
        file.write(run.encode(report))
    print(json.dumps(report['summary'], indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, choices=(0, 1), default=0)
    cli.add_argument('--warmup', type=int, default=4)
    cli.add_argument('--steps', type=int, default=12)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--include-none', action='store_true',
                     help='Also retain the full RGB graph. This may exceed available memory.')
    cli.add_argument('--check', action='store_true', help='Only verify the original CPU archive and B4 order')
    benchmark(cli.parse_args())
