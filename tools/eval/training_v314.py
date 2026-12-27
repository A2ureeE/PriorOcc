"""Real temporal training resource check, never a validation accuracy run."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import gc
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import camera as model, projection as lift
from tools.eval import fit_v312 as fit, package_v308 as weights

tip, old, x, t, joint = fit.tip, fit.old, fit.x, fit.t, fit.joint
digest, require = fit.digest, fit.require
MIB = 2**20


def setup(args):
    source = digest(args.source)
    net = model.Camera(replay=not args.no_replay).load_m1(args.source)
    modules, channel, motion = weights.load(0, source)
    net.projection.net.load_state_dict(modules['student'].net.state_dict())
    read = model.Observation()
    with torch.no_grad():
        net.projection.channel.copy_(channel)
        read.weight.copy_(modules['observation'].weight[-2:, :3])
    clock = fit.read('refit', -1, list(range(242)), [], source, fit.files())[0].requires_grad_(True)
    net = net.to(memory_format=torch.channels_last)
    return nn.ModuleDict(dict(body=net, observation=read, clock=clock)).cuda().train(), motion, source


def cases(size):
    data, pack = x.f.labels.open_train()
    starts = [j for j in range(len(data.ids)) if data.geometry['gaps'][j, 1] == 0.]
    idx = np.array(starts[:size])[:, None] + np.arange(3)
    require(len(idx) == size and all(j in data.anchors for j in idx[:, 2]), 'Need distinct training clips')
    labels = t.train.score_targets(pack, data.ids)
    # prepare_eval checks for a complete chronology. Retain just the clips in the measurement.
    plans = old.bank.prepare_eval(data, labels, list(range(len(data.ids))))
    steps = [[plans[j] for j in col] for col in idx.T]
    del labels, plans, pack
    rgb = t.table.images('train')
    samples = []
    for group in idx.T:
        k, e = [torch.as_tensor(data.geometry[key][group]).float() for key in ('K', 'lidar')]
        samples.append([item.contiguous().pin_memory() for item in (rgb[group], k, e)])
    require(all(data.scenes[j] == data.scenes[j+2] for j in idx[:, 0]), 'Mixed scenes')
    return data, (steps, samples), idx.tolist()


def batch(values):
    return [v.cuda(non_blocking=True) for v in values]


@torch.no_grad()
def check(net, data, inputs):
    j = inputs[0][0][0].index
    frame = inputs[1][0][0][:1].cuda()
    # Match the certified cropped image cache, including channel reversal.
    y, _ = net['body'].encoder(model.normalize(frame), False)
    target = data.features[j].cuda()
    err = float((y - target).norm() / target.norm())
    require(err < 2.e-4, f'RGB mismatch {err}')
    return dict(frame=j, fpn_relative=err)


def forward(net, inputs):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return net['body'](*batch(inputs))


@torch.no_grad()
def previous(net, motion, data, bundle, histories):
    steps, inputs = bundle
    memory = [None] * len(histories)
    ids = torch.arange(640000, device='cuda')
    for frames, images in zip(steps[:2], inputs[:2]):
        out, prior = forward(net, images)
        for b, step in enumerate(frames):
            links = histories[b].observe(out[b], data, step, [motion], False)
            require(links[1] is None, 'Unexpected older track')
            hint = prior[b].half()
            now = net['observation'].select(out[b], hint, ids).reshape(200, 200, 16, 18).half().contiguous()
            maps = old.route.trajectory(step.pose, 200, 200, out.device)
            memory[b] = fit.packet(now, memory[b], F.pad(hint, (0, 3)), step, maps, None)[0]
        del out, prior
    return memory


def prepare(head):
    """Build two differentiable decision tables, preserving the inference layout."""
    def table(h):
        return torch.cat([h.routes.softmax(1), h.agreement.index_select(-1, h.groups).flatten(1),
                          h.bias.exp()[None, :].expand(5, -1),
                          h.direction.index_select(-1, h.groups).flatten(1)], 1).contiguous()
    return table(head), 2, table(head.occupancy)


def objective(net, motion, data, bundle, memory, histories, iteration, verify):
    steps, inputs = bundle
    raw, hint = forward(net, inputs[-1])
    cfg = prepare(net['clock'])
    if verify:
        torch.testing.assert_close(cfg, t.kernel.prepare(net['clock']), rtol=0., atol=0.)
    values, nlinks, checks = [], [], []
    for b, step in enumerate(steps[-1]):
        # Discrete object association is an observed constant during backward.
        with torch.no_grad():
            links = histories[b].observe(raw[b], data, step, [motion], False)[1]
            require(links is not None and not step.cold, 'Incorrect history length')
            nlinks.append([len(h.site) for h in links])
            maps = old.route.trajectory(step.pose, 200, 200, raw.device)
            plans = [old.move.prepare(h, 'split', bool(i)) for i, h in enumerate(links)]
            draw = tip.sample(step, iteration)
            selection = tip.gather(draw, maps.cpu().numpy(), plans)
            w = fit.channel.base.cuda(tip.compile_window(selection, plans))
        active = net['observation'].select(raw[b], hint[b].half(), w.positions[0])
        before = memory[b].view(-1, 18).index_select(0, w.positions[1])
        pair = torch.stack([active.half(), before])
        sem, occ = fit.base.output(pair, w, cfg)
        values.append((sem, occ, w.y))
        if verify:
            with torch.no_grad():
                allsites = torch.arange(640000, device=raw.device)
                now = net['observation'].select(raw[b], hint[b].half(), allsites)
                now = now.view(200, 200, 16, 18).half().contiguous()
                dense = joint.predict(now, memory[b], maps, step, cfg, links)
                out = tip.law.decide(sem, occ)
                ref = dense.view(5, -1)[w.time, torch.as_tensor(draw[1], device=raw.device)]
                diff = int((out != ref).sum())
                require(diff < 3, f'Temporal supervision mismatch {diff}')
                checks.append(dict(frame=step.index, n=len(ref), diff=diff))
    a, b, y = [torch.cat(items) for items in zip(*values)]
    count = y.bincount(minlength=18)
    weight = count.clamp_min(1).float().rsqrt()
    weight[-1] = 0.
    weight *= len(y) / (count * weight).sum().clamp_min(1.)
    mask, sem = tip.train_loss(a, b, y, weight)
    return mask + sem, nlinks, checks


def group(name):
    if name.startswith('body.projection.'):
        return 'student' if '.net.' in name else 'channel'
    if name.startswith('body.encoder.'):
        return 'encoder_' + name.split('.')[2]
    return name.split('.')[1 if name.startswith('body.') else 0]


def diagnostics(net):
    parts = {}
    for k, p in net.named_parameters():
        require(p.grad is not None, f'Disconnected parameter {k}')
        parts.setdefault(group(k), []).append(p.grad.detach().float().square().sum())
    total = torch.stack([torch.stack(v).sum() for v in parts.values()]).sqrt().tolist()
    norms = dict(zip(parts, total))
    require(all(np.isfinite(v) and v > 0 for v in total), f'Broken gradient path {norms}')
    return norms


def train(net, motion, data, bundle, args):
    params = dict(net.named_parameters())
    optimizer = torch.optim.AdamW(params.values(), lr=1.e-5, weight_decay=1.e-4, fused=True)
    # Store only small parameter probes for a direct before/after check.
    probes = {k: p.detach().flatten()[:64].clone() for k, p in params.items()}
    rows = []
    gc.collect()
    torch.cuda.empty_cache()
    for iteration in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        histories = [joint.Memory() for _ in range(args.batch)]
        torch.cuda.synchronize()
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated() / MIB
        memory = previous(net, motion, data, bundle, histories)
        loss, links, checked = objective(net, motion, data, bundle, memory, histories, iteration, iteration == 0)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(params.values(), 5., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        allocated = torch.cuda.max_memory_allocated() / MIB
        reserved = torch.cuda.max_memory_reserved() / MIB
        row = dict(iteration=iteration, seconds=elapsed, start_mib=baseline, peak_mib=allocated,
                   reserved_mib=reserved, loss=float(loss), norm=float(grad), links=links, checks=checked)
        if iteration == 0 or iteration == args.steps - 1:
            row['clipped'] = diagnostics(net)
        rows.append(row)
        print('step', iteration, {k: row[k] for k in ('seconds','peak_mib','reserved_mib','loss','norm','links')},
              flush=True)
        del memory, histories, loss
    # Check that every block actually changed over the optimization run.
    groups = {}
    for k, p in params.items():
        groups.setdefault(group(k), []).append((p.detach().flatten()[:64] - probes[k]).abs().max())
    delta = {k:float(torch.stack(v).max()) for k, v in groups.items()}
    require(all(np.isfinite(v) and v > 0 for v in delta.values()), f'No update {delta}')
    return dict(steps=rows, maximum_change_probes=delta,
                optimizer_entries=len(optimizer.state), tensors=len(params))


def main(args):
    require(not args.out.exists() and args.steps >= 3 and 1 <= args.batch <= 6, 'Fresh recording required')
    torch.manual_seed(314)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, motion, source = setup(args)
    data, clips, indices = cases(args.batch)
    check_forward = check(net, data, clips)
    print('paired', indices, check_forward, flush=True)
    support = [Path(__file__), Path(model.__file__), Path(lift.__file__), Path(weights.__file__),
               weights.ROOT/'record.json', fit.ROOT/'refit'/'-1'/'record.json', Path(fit.__file__),
               t.cache.REPORT, t.table.CAMERA_META]
    files = {**fit.files(), **{str(p):digest(p) for p in support}}
    result = train(net, motion, data, clips, args)
    data = dict(inputs=files, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                source=source, train_frames=indices, batch=args.batch, replay=not args.no_replay,
                sample_sites_per_clip=tip.N, history_grad=False, rgb_frames_per_update=3*args.batch,
                sensors_per_clip=6, autocast='bfloat16', stochastic_probe=check_forward, optimizer='fused_AdamW',
                parameters=sum(p.numel() for p in net.parameters()), motion_frozen=len(motion), **result)
    require(result['tensors'] == result['optimizer_entries'], 'Incomplete optimizer state')
    args.out.mkdir(parents=True)
    (args.out/'record.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--no-replay', action='store_true')
    main(p.parse_args())
