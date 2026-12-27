"""CPU audit of real B4 loss, derivatives and one update. No validation labels or GPU."""
from argparse import ArgumentParser
from collections import Counter
from functools import wraps
import gc
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v191 as p, student_run_v191 as entry
from tools.eval import student_run_v175 as baseline


def schedules(dataset, seed, epochs=6):
    previous = p.ancestry(dataset)
    result = {}
    for arm in p.ARMS:
        stats = Counter()
        by_size, scenes = Counter(), Counter()
        mirrors = np.zeros((len(dataset), 6), dtype=np.int32)
        order = sha256()
        for epoch in range(epochs):
            batches = p.batches(dataset, arm, seed, epoch)
            order.update(baseline.encode(batches))
            for ids in batches:
                tokens = tuple(dataset.tokens[i] for i in ids)
                parents = p.links(previous, tokens)
                flags = p.flags(tokens, parents, seed, epoch, arm.endswith(('_sync', '_reuse')))
                mirrors[ids] += np.array(flags, dtype=np.int32).reshape(-1, 6)
                distinct = len({dataset.scenes[i] for i in ids})
                linked = sum(x >= 0 for x in parents)
                scenes[distinct] += 1
                by_size[len(ids)] += 1
                stats.update(batches=1, anchors=len(ids), links=linked,
                             total_views=12*len(ids), loaded_views=12*len(ids)-6*linked,
                             encoded_views=12*len(ids)-(6*linked if arm.endswith('_reuse') else 0),
                             raw_targets=5*len(ids),
                             distinct_targets=len({dataset.indices[i]+j for i in ids for j in range(5)}))
            if epoch % 2 == 1:
                p.require((mirrors == (epoch+1)//2).all(), 'Unbalanced per-camera visits')
        result[arm] = dict(stats, batches_by_size=dict(by_size), batches_by_scene_count=dict(scenes),
                           mirrored=int(mirrors.sum()), order=order.hexdigest())
    return result


def guarded_cpu(module):
    # Bound RAM without shrinking the actual 24-image batch. CUDA uses the
    # original whole-encoder checkpoint from protocol_v150, not this helper.
    direct = module.forward

    @wraps(direct)
    def forward(x):
        return checkpoint(direct, x, use_reentrant=False) if torch.is_grad_enabled() else direct(x)

    module.forward = forward


def digest(x):
    return sha256(x.detach().contiguous().numpy()).hexdigest()


def pilot(run, opts, ds, paths, batch):
    core = run.initialize(opts, ds, paths).train()
    opt = torch.optim.AdamW(run.groups(core), weight_decay=1.e-4, foreach=False, fused=False)
    for stage in ('stem', 'layer1', 'layer2', 'layer3', 'layer4'):
        guarded_cpu(getattr(core.encoder, stage))
    frozen = {k: digest(v) for k, v in core.named_buffers() if 'running_' in k or 'num_batches' in k}
    timing, cache, hashes = {}, {}, {}
    frames, calculate = core._frame, core._losses

    def frame(x, train):
        start = perf_counter()
        y = frames(x, train)
        key = 'current' if train else 'history'
        timing[key+'_views'] = len(x.rgb)
        timing[key+'_s'] = perf_counter()-start
        return y

    def capture(inputs, target, now, dp, aux, old):
        p.require(not old.requires_grad and now.requires_grad, 'Unexpected temporal gradient')
        hashes['current'] = digest(now)
        hashes['history'] = digest(old)
        cache['history'] = old.detach()
        return calculate(inputs, target, now, dp, aux, old)

    core._frame, core._losses = frame, capture
    torch.manual_seed(631+opts.seed)
    start = perf_counter()
    result = core.train_step(batch)
    timing['forward_s'] = perf_counter()-start
    start = perf_counter()
    result['loss'].backward()
    timing['backward_s'] = perf_counter()-start
    norms = run.train.norms(core)
    p.require(min(norms) > 0 and np.isfinite(norms).all(), 'Missing or non-finite gradient')
    cache['grad'] = {k: v.grad.detach().clone() for k, v in core.named_parameters() if v.grad is not None}
    norm = torch.nn.utils.clip_grad_norm_(core.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    cache['update'] = {k: v.detach().clone() for k, v in core.named_parameters()}
    p.require(all(digest(v) == frozen[k] for k, v in core.named_buffers() if k in frozen),
              'Batch statistics changed')
    p.require(core.visits == dict.fromkeys(batch['token'], 1) and core.active_mask is None,
              'Lost training visits or retained orientation')
    summary = dict(mode=opts.mode, losses=result['log_vars'], norm=float(norm), branch_norms=norms,
                   n_gradients=len(cache['grad']), timing=timing, logits=hashes,
                   peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   rng=digest(torch.get_rng_state()))
    print(opts.mode, timing, 'loss', result['log_vars']['loss'], 'peak MiB', summary['peak_process_MiB'],
          flush=True)
    # Break the CPU instrumentation's bound-method references before next trial.
    del core._frame, core._losses
    return summary, cache


def compare(a, b):
    p.require(a.keys() == b.keys(), 'Mismatched derivative support')
    mass, diff, peak, count = 0., 0., 0., 0
    for k, x in a.items():
        delta = (x-b[k]).double()
        mass += float(x.double().square().sum())
        diff += float(delta.square().sum())
        peak = max(peak, float(delta.abs().max()))
        count += int(delta.count_nonzero())
    return dict(relative_l2=(diff/max(mass, 1.e-30))**.5, max_abs=peak, changed=count)


def paired(run, opts, ds, val, kind):
    opts.mode = kind+'_sync'
    paths = run.inputs(opts, ds, val)
    signature = run.identity(opts, ds, val, paths)
    order = run.batches(len(ds), opts.seed, 0, 4)
    previous = p.ancestry(ds)
    intended = 3 if kind == 'chain' else 2
    ids = next(ids for ids in order if len(ids) == 4 and
               p.links(previous, [ds.tokens[i] for i in ids]).count(-1) == 4-intended)
    start = perf_counter()
    batch = next(iter(run.loader(ds, [ids], 0, opts.seed)))
    grouped_io = perf_counter()-start
    start = perf_counter()
    original = ds.batch(ids)
    original_io = perf_counter()-start
    p.require(batch.keys() == original.keys() and all(
        torch.equal(v, original[k]) if torch.is_tensor(v) else v == original[k] for k, v in batch.items()),
        'Coalesced loader changed data or targets')
    del original
    print('Verified grouped inputs', kind, ids, flush=True)
    a, aa = pilot(run, opts, ds, paths, batch)
    gc.collect()
    opts.mode = kind+'_reuse'
    optimized = run.identity(opts, ds, val, paths)
    p.require({k: v for k, v in optimized.items() if k not in ('mode', 'reuse')} ==
              {k: v for k, v in signature.items() if k not in ('mode', 'reuse')}, 'Arm mismatch')
    b, bb = pilot(run, opts, ds, paths, batch)
    gc.collect()
    p.require(a['rng'] == b['rng'] and a['logits']['current'] == b['logits']['current'],
              'Mismatched current logits or sampling stream')
    delta = {k: compare(aa[k], bb[k]) for k in ('grad', 'update')}
    old, new = aa['history'], bb['history']
    delta['history_max_abs'] = max(float((x-y).abs().max()) for x, y in zip(old, new))
    delta['history_argmax_changed'] = sum(int((x.argmax(-1) != y.argmax(-1)).sum())
                                           for x, y in zip(old, new))
    delta['loss_max_abs'] = max(abs(a['losses'][k]-b['losses'][k]) for k in a['losses'])
    print('B4 comparison', kind, delta, flush=True)
    return dict(identity=signature, indices=ids, tokens=batch['token'], grouped_io_s=grouped_io,
                original_io_s=original_io, direct=a, reused=b, delta=delta)



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--kind', choices=('pairs', 'chain', 'schedules'), required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    p.require(not args.out.exists(), 'Use a fresh report path')
    p.windows.worker_init(0)
    run = entry.runner()
    opts = run.parser().parse_args(['--root', str(args.root), '--version', 'v1.0-mini',
                                    '--seed', str(args.seed), '--out', str(args.out)])
    run.configure(opts.seed)
    ds, val = p.windows.build_datasets(opts.root, opts.version, check_files=False)
    if args.kind == 'schedules':
        data = dict(train_id=ds.identity, arms={seed: schedules(ds, seed) for seed in (0, 1)})
    else:
        data = paired(run, opts, ds, val, args.kind)
    data.update(check_sha256=run.digest(Path(__file__)), runtime='one CPU thread, FP32, stage checkpoints',
                torch=str(torch.__version__))
    with args.out.open('xb') as file:
        file.write(run.encode(data))


if __name__ == '__main__':
    main()
