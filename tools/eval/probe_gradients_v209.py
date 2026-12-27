"""Local gradients in the actual v150 camera heads. No joint inference, fitting or development split."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_directions_v209 as checks, protocol_v209 as protocol
from tools.eval import stream_trained_camera as live

ev, reg, require = checks.ev, checks.reg, checks.require
b = live.train.b
MODES = ('horizontal','vertical','opposite','own','any','occupancy')


def model(path, seed, scenes):
    info = json.loads(path.with_suffix('.json').read_text())
    require(info['model'] == live.train.BASE_MODEL and info['mode'] == 'reflect' and
            info['seed'] == seed and info['epochs'] == 6 and info['batch'] == 4 and
            info['teacher'] is None and info['use_history'] and set(info['train_scenes']) == scenes,
            'Use only v150 trained checkpoints')
    core = live.load_core(path, info)
    require(core.projector is None and not core.spatial.requires_prior and
            core.spatial.lifter.visual_marginal, 'Unexpected predictor')
    return core, info['sha256']


def groups(sensor, hits, mode):
    d, y = hits
    anchor, selected = ev.selection(sensor, hits, mode)
    visible = y >= 0
    moving = ((y >= 2) & (y <= 7)) | (y == 9) | (y == 10)
    mixed = moving & ((y >= 11) & (y <= 14)).any(0)
    has = anchor < 88
    far = has & (d-anchor >= 3)
    return dict(visible=visible & has, movable=moving & has, car=(y == 4) & has, ped=(y == 7) & has,
                crossing=mixed & has, far=moving & far, far_car=(y == 4) & far, far_ped=(y == 7) & far,
                selected=selected, selected_car=selected & (y == 4), selected_ped=selected & (y == 7),
                same_cell=moving & selected.any(0) & ~selected, anchor=moving & has & (d == anchor))


def examples(ds, projector, indices, encoder):
    feats, pts, quad, gt, visible = [], [], [], [], []
    for i in indices:
        r, t = ds.geometry(i), ds.indices[i]
        r['image_valid'] = np.array([False, True])
        rgb = torch.from_numpy(reg.windows.window['load_rgb'](r)[1])
        normalized = reg.windows.adapter['normalize_views'](rgb[None], 'cpu')
        with torch.no_grad():
            feats.append(encoder.encode(normalized, return_scales=False).float())
        pts.append(reg.windows.adapter['frustum'](torch.from_numpy(r['s2e'][None, 1]),
                                                 torch.from_numpy(r['K'][None, 1]), 'cpu'))
        quad.append(projector.frame(ds.tokens[i], ds._lidar[t], r['K'][1], r['s2e'][1]))
        target, mask = ds.targets(i)
        gt.append(torch.from_numpy(target))
        visible.append(torch.from_numpy(mask))
    return torch.cat(feats), torch.cat(pts), torch.cat(quad), torch.stack(gt), torch.stack(visible)


def gather(tensor, labels):
    """Gather [quadrant,ray] targets without retaining a dense class-by-depth tensor."""
    return tensor.movedim(1, 0).flatten(1).gather(0, labels.clamp_min(0))


def summarize(mask, values):
    return dict(n=int(mask.sum()), **{k: float(v[mask].double().sum()) for k, v in values.items()})


def probe(core, batch, add):
    feat, pts, quad, gt, mask = batch
    net = core.spatial
    near, sensor = ev.unpack(quad)
    q, pairs, hits = b.surface.surface_targets(pts, gt, mask, b.GRID_CFG, return_hits=True)
    d, y = hits
    raw = net.depth_conv(feat)
    dp, sv, a, u, v = net.lifter.forward_marginal(raw[:, :88], raw[:, 88:])
    pack = (sv, a, u, v, net.lifter)
    joint = .2*b.joint_support_loss(dp, pts, pack, None, q, gt, mask, core.weights)
    old = .5*b._depth_loss(dp, near)
    visible = net.lifter.vis_2d_ce_loss(sv, q, weight=.25)
    pair = .2*b.surface.pair_loss(pack, pairs, 88, 704)
    params = tuple(net.depth_conv.parameters())+tuple(net.lifter.parameters())

    def gradient(loss):
        inputs = (raw, sv, *params)
        result = torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
        require(result[0] is not None and result[1] is not None, 'No joint gradient')
        gx, gs = (result[0][:, :88].detach(), result[1].detach())
        full = torch.cat([(x if x is not None else torch.zeros_like(p)).detach().flatten()
                          for p, x in zip(params, result[2:])]).double()
        require(all(torch.isfinite(x).all() for x in (gx, gs, full)), 'Nonfinite camera gradient')
        return gx, gs, full

    gx, gs, gz = gradient(old)
    jx, js, jz = gradient(joint)
    bx, bs, bz = gradient(old + joint + visible + pair)
    require(torch.allclose(bx, gx+jx, atol=2.e-10, rtol=2.e-5), 'Unexpected direct depth gradient')
    valid = near >= 1.
    d0 = ((near-1.)*2).long().clamp(0,87)
    p0 = dp.detach().gather(1, d0[:, None])[:, 0]
    expected = dp.detach().clone()
    expected.scatter_add_(1, d0[:, None], -torch.ones_like(p0[:, None]))
    expected *= (.5/valid.sum())*(valid & (p0 >= 1.e-6))[:, None]
    require(torch.allclose(gx, expected, atol=1.e-10, rtol=1.e-5), 'Depth gradient drift')
    px = gather(gx, d)
    pj = gather(jx, d)
    pb = gather(bx, d)
    ps = gather(bs, y)
    for mode in MODES:
        delta = .5*ev.event_delta(dp, hits, sensor, mode)
        dx, ds, dz = gradient(delta)
        alt, total = gather(gx+dx, d), gather(bx+dx, d)
        sem = gather(bs+ds, y)
        masks = groups(sensor, hits, mode)
        fields = dict(old_down=px > 0, joint_up=pj < 0, joint_down=pj > 0, event_down=alt > 0,
                      both_old_down=pb > 0, both_new_down=total > 0, fixed=(pb > 0) & (total <= 0),
                      broken=(pb <= 0) & (total > 0), semantic_down=ps > 0,
                      semantic_fixed=(ps > 0) & (sem <= 0), semantic_broken=(ps <= 0) & (sem > 0),
                      abs_old=px.abs(), old_penalty=px.relu(), new_penalty=alt.relu(),
                      both_old_penalty=pb.relu(), both_new_penalty=total.relu(),
                      semantic_change=(sem-ps).abs(), semantic_abs=ps.abs())
        for group, use in masks.items():
            add('hits', mode, group, summarize(use, fields))
        active = masks['selected'].any(0).reshape_as(near)
        after = (gx+dx).gather(1, d0[:, None])[:, 0]
        before = gx.gather(1, d0[:, None])[:, 0]
        require(torch.allclose(dx.movedim(1,-1)[~active], torch.zeros_like(dx.movedim(1,-1)[~active])),
                'Changed depth target in an untouched cell')
        require((alt[masks['selected']] <= 1.e-10).all() and (after[active] <= 1.e-10).all(),
                'Negative supervision of a permitted depth')
        for name, reference in [('nearest',gz), ('joint', jz), ('heads', bz)]:
            stats = dict(batches=1, rays=int(valid.sum()), active=int(active.sum()),
                         anchor_new_down=int((after[active] > 1.e-10).sum()),
                         anchor_positive_before=float((-before[active]).sum()),
                         anchor_positive_after=float((-after[active]).sum()),
                         old_sq=float(reference.square().sum()), delta_sq=float(dz.square().sum()),
                         dot=float(reference@dz), loss_before=float(old.detach()),
                         delta=float(delta.detach()))
            add('vectors', mode, name, stats)
    return int(len(gt))


def run(root, weights, ref, output, per_scene):
    require(not output.exists(), 'Use a fresh directory')
    reg.windows.worker_init(0)
    ds, _ = checks.prior.exact.train(root)
    evidence = json.loads((ref/'summary.json').read_text())
    require(ds.identity == evidence['train'] and evidence['sha256'][Path(ev.__file__).name] ==
            reg.digest(Path(ev.__file__)), 'Geometry/source changed')
    projector = ev.Projector(ds)
    scenes = sorted(set(ds.scenes))
    groups = {}
    for scene in scenes:
        ids = [i for i, name in enumerate(ds.scenes) if name == scene]
        loc = np.arange(len(ids)) if not per_scene else np.linspace(0,len(ids)-1,per_scene).astype(int)
        groups[scene] = [[ids[i] for i in loc[j:j+4]] for j in range(0,len(loc),4)]
    tables = defaultdict(lambda: defaultdict(Counter))
    identifiers, files = {}, [Path(__file__),Path(protocol.__file__),Path(ev.__file__),ref/'summary.json',
                              Path(b.__file__),Path(b.surface.__file__), Path(live.train.ar.core.__file__)]
    for seed in (0,1):
        core, signature = model(weights/f'student_{seed}.pt', seed, set(scenes))
        identifiers[seed] = signature
        n = 0
        for scene in scenes:
            def add(table, mode, group, stats):
                for split in (scene, 'total'):
                    tables[table][seed, split, mode, group].update(stats)
            for ids in groups[scene]:
                batch = examples(ds, projector, ids, core.encoder)
                n += probe(core, batch, add)
                del batch
            print(seed, scene, n, tables['hits'][seed, 'total', 'own', 'selected']['n'], flush=True)
        del core
    info = dict(train=ds.identity, models=identifiers, indices=groups, examples_per_seed=n,
                source_sha256={p.name: reg.digest(p) for p in files})
    checks.save(output, tables, {k: ['seed','split','mode','group'] for k in tables}, info)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--ref', type=Path, default=Path('experiment_reports/v209_directions'))
    p.add_argument('--weights', type=Path, default=Path('work_dirs/v150_finetune/reflect'))
    p.add_argument('--per-scene', type=int, choices=(0,4,8,12,16), default=4)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(), args.weights, args.ref, args.out, args.per_scene)
