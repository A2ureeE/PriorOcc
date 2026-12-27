"""Single-process CPU audit of one real B4 update and the encoder's saved tensors."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v195 as protocol, windows_v173 as windows

views = protocol.views


def require(ok, message):
    if not ok:
        raise ValueError(message)


def named_hash(items):
    key = sha256()
    for name, value in items:
        key.update(str((name, tuple(value.shape), str(value.dtype))).encode())
        key.update(value.detach().contiguous().numpy().tobytes()
                   if value.dtype != torch.bfloat16 else value.detach().contiguous().view(torch.int16).numpy())
    return key.hexdigest()


class Saved:
    """Count only distinct storage retained for backward, excluding resident model storage."""
    def __init__(self, model):
        self.seen = {t.untyped_storage().data_ptr() for t in (*model.parameters(), *model.buffers())}
        self.bytes = Counter()
        self.saved = Counter()

    def pack(self, tensor):
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in self.seen and storage.nbytes():
            self.seen.add(ptr)
            self.bytes[str(tensor.dtype)] += storage.nbytes()
            self.saved[str(tensor.dtype)] += 1
        return tensor.detach()

    def scope(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)


def conv_mac(layer, x):
    n, channels, h, w = x.shape
    out = [(side+2*pad-dil*(kernel-1)-1)//stride+1 for side, pad, dil, kernel, stride in zip(
        (h, w), layer.padding, layer.dilation, layer.kernel_size, layer.stride)]
    return n * out[0] * out[1] * layer.out_channels * (channels//layer.groups) * (
        layer.kernel_size[0] * layer.kernel_size[1])


class Meter:
    def __init__(self, encoder):
        self.phase = 'unknown'
        self.mac = Counter()
        self.calls = Counter()
        self.saved = Saved(encoder)
        self.hashes = {}
        self.durations = {}
        self.handles = [module.register_forward_pre_hook(self.observe)
                        for module in encoder.modules() if isinstance(module, nn.Conv2d)]

    def observe(self, module, args):
        # A non-reentrant checkpoint can exit before the last post-hook.
        self.mac[self.phase] += conv_mac(module, args[0])
        self.calls[self.phase] += 1

    def close(self):
        for h in self.handles:
            h.remove()


def cpu_reader(core, meter):
    """Emulate the CUDA recipe's dtype boundaries. Spatial and losses remain FP32."""
    def frame(x, train):
        key = meter.phase = 'current' if train else 'history'
        start = perf_counter()
        rgb = views.reflect(x.rgb, core.active_mask)
        with meter.saved.scope() if train else nullcontext():
            with torch.autocast('cpu', dtype=torch.bfloat16):
                feat = protocol.encode(core.encoder, rgb, core.arm)
        require(feat.dtype == torch.bfloat16 and feat.requires_grad == train, 'Unexpected RGB output')
        meter.durations[key] = perf_counter()-start
        meter.hashes[key+'_feat'] = named_hash([(key, feat)])
        out = core.spatial.forward_frame(views.reflect(feat, core.active_mask), None, x.points,
                                         batch_size=len(rgb)//6, return_aux=train)
        if train:
            return out
        return (out[0].half(), *out[1:])

    return frame


def audit(root, seed, arm):
    windows.worker_init(0)
    run = protocol.runner()
    opts = run.parser().parse_args(['--root', str(root), '--version', 'v1.0-mini', '--mode', arm,
                                    '--batch', '4', '--seed', str(seed), '--out', 'work_dirs/v195_unused'])
    ds, val = windows.build_datasets(root, opts.version, check_files=False)
    paths = run.inputs(opts, ds, val)
    identity = run.identity(opts, ds, val, paths)
    require(identity['samples'] == 4096 and identity['batch'] == 4, 'Expected the full B4 schedule')
    core = run.initialize(opts, ds, paths).train()
    opt = torch.optim.AdamW(run.groups(core), weight_decay=1.e-4, foreach=False, fused=False)
    ids = run.batches(len(ds), seed, 0, 4)[0]
    batch = next(iter(run.loader(ds, [ids], 0, seed)))
    meter = Meter(core.encoder)
    core._frame = cpu_reader(core, meter)
    hashes = meter.hashes
    hashes['input'] = named_hash(sorted((k, v) for k, v in batch.items() if torch.is_tensor(v)))
    hashes['initial_model'] = named_hash(core.state_dict().items())
    torch.manual_seed(631+seed)
    print('B4', arm, seed, ids, flush=True)
    start = perf_counter()
    result = core.train_step(batch)
    meter.durations['forward'] = perf_counter()-start
    require(result['num_samples'] == 4 and not core.encoder.training and core.spatial.training and
            core.visits == dict.fromkeys(batch['token'], 1) and core.active_mask is None,
            'Mismatched camera protocol')
    print('Forward', meter.durations['forward'], 's. Saved MiB', sum(meter.saved.bytes.values())/2**20,
          flush=True)
    meter.phase = 'backward'
    start = perf_counter()
    result['loss'].backward()
    meter.durations['backward'] = perf_counter()-start
    meter.close()
    norms = run.train.norms(core)
    require(min(norms) > 0 and np.isfinite(norms).all(), 'Disconnected branch')
    params = dict(core.named_parameters())
    active = [(k, v.grad) for k, v in params.items() if v.grad is not None]
    hashes['all_gradients'] = named_hash(active)
    total = torch.nn.utils.clip_grad_norm_(params.values(), 5., error_if_nonfinite=True)
    opt.step()
    hashes['updated_model'] = named_hash(core.state_dict().items())
    hashes['optimizer'] = named_hash((k+'/'+field, state) for k, v in params.items()
                                     for field, state in sorted(opt.state.get(v, {}).items()))
    hashes['rng'] = named_hash([('rng', torch.get_rng_state())])
    print('Backward', meter.durations['backward'], 's. Gradients', len(active), hashes['all_gradients'],
          'loss', result['log_vars']['loss'], flush=True)
    return dict(identity=identity, audit_sha256=run.digest(Path(__file__)), tokens=batch['token'],
                indices=ids, hashes=hashes, gradients=len(active), branch_norms=norms, norm=float(total),
                losses=result['log_vars'], mac=dict(meter.mac), calls=dict(meter.calls),
                saved_storage_count=dict(meter.saved.saved), saved_storage_bytes=dict(meter.saved.bytes),
                measured_s=meter.durations, peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                runtime='one CPU thread, BF16 RGB, FP32 spatial, FP16 history, unfused AdamW')



def compare(rows):
    indexed = {row['identity']['mode']: row for row in rows}
    require(len(rows) == len(indexed) == 3 and set(indexed) == set(protocol.ARMS), 'Missing replay arm')
    original = indexed['replay_full']
    reference = {k: v for k, v in original['identity'].items() if k != 'mode'}
    totals = {}
    for tag, item in indexed.items():
        require(reference == {k: v for k, v in item['identity'].items() if k != 'mode'}, 'Identity mismatch')
        for key in ('tokens', 'indices', 'audit_sha256', 'runtime', 'gradients', 'norm', 'branch_norms',
                    'losses', 'hashes'):
            require(item[key] == original[key], 'Observed mismatch in '+key)
        per = item['mac']['current']
        extra = item['mac'].get('backward', 0)
        require(per > 0 and per == item['mac']['history'] == original['mac']['current'], 'Different inputs')
        totals[tag] = dict(saved_MiB=sum(item['saved_storage_bytes'].values())/2**20,
                           recomputed_GMAC=extra/1.e9,
                           avoided_GMAC=(per-extra)/1.e9,
                           fractional_encoder_saving=(per-extra)/(5*per))
    require(totals['replay_full']['avoided_GMAC'] == totals['replay_none']['recomputed_GMAC'] == 0
            and 0 < totals['replay_early']['avoided_GMAC'] < totals['replay_none']['avoided_GMAC'],
            'Unexpected recomputation work')
    return dict(seed=reference['seed'], compared=protocol.ARMS, gradients=original['gradients'],
                same_update=True, totals=totals)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path)
    cli.add_argument('--seed', type=int, choices=(0, 1), default=0)
    cli.add_argument('--out', required=True, type=Path)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--arm', choices=protocol.ARMS)
    command.add_argument('--compare', nargs=3, type=Path)
    opts = cli.parse_args()
    require(not opts.out.exists(), 'Use a fresh report path')
    if opts.arm:
        require(opts.root is not None, 'Expected the nuScenes root')
        data = audit(opts.root, opts.seed, opts.arm)
    else:
        data = compare([json.loads(path.read_text()) for path in opts.compare])
        print(data)
    with opts.out.open('x') as file:
        json.dump(data, file, sort_keys=True, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
