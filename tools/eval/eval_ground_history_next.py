"""Evaluate the sparse three-frame ground decision on a fixed Next checkpoint.

Uses the unaugmented inference pipeline for both splits. Only the small probe
is fitted. Validation predictions do not take a camera mask or LiDAR as input.
"""
import argparse
from pathlib import Path
import random
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch


probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_parallax.py'))))
cam = probe.cam


def sample_indices(infos, limit, seed):
    if limit == 0:
        return list(range(len(infos)))
    groups = {}
    for i, item in enumerate(infos):
        groups.setdefault(item['scene_token'], []).append(i)
    if limit < 0 or limit > len(groups):
        raise ValueError('Request one anchor per distinct scene or use zero for all')
    rng = random.Random(seed)
    return [rng.choice(groups[k]) for k in rng.sample(sorted(groups), limit)]


def physical_sites(ijk, grid, levels, bda):
    lower = ijk.new_tensor([grid[k][0] for k in 'xyz'], dtype=torch.float32)
    step = lower.new_tensor([grid['x'][2], grid['y'][2],
                             (grid['z'][1]-grid['z'][0])/levels])
    return ((ijk.float()+.5)*step+lower) @ torch.inverse(bda.float()).T


def geometry(ijk, grid, levels, inputs):
    """Select a current camera by distance to image centre, then keep that camera."""
    images, sensor, poses, intrinsic, rot, trans, bda = inputs
    frames, n = 3, images.size(1)//3
    size = images.shape[-2:]
    xyz = physical_sites(ijk, grid, levels, bda[0])
    # Camera matrices are time-major. Remove the large global translation in fp64.
    relative = torch.inverse(poses[0, :1].double()) @ poses[0].double()
    key = (relative @ sensor[0].double()).float()
    lo, hi, _ = grid['depth']
    rays = cam.camera_rays(xyz, key, intrinsic[0], rot[0], trans[0], size, (lo, hi))
    rays = rays.reshape(frames, n, len(ijk), 3)
    inside = (rays[0].abs() < 1).all(-1)
    radius = rays[0, ..., :2].square().sum(-1)
    owner = radius.masked_fill(~inside, float('inf')).argmin(0)
    return rays, torch.where(inside.any(0), owner, -1)


@torch.no_grad()
def read(model, inputs):
    """Collect the actual two semantic channels before BEV pooling, once per frame."""
    pairs, depths = [], []
    def semantic_hook(module, inp, result):
        pairs.append(result[1].float().softmax(1)[:, 11:14:2].contiguous())
    def depth_hook(module, inp, result):
        depths.append(result[1].float())
    h1 = model.semantic_injector.register_forward_hook(semantic_hook)
    h2 = model.img_view_transformer.register_forward_hook(depth_hook)
    try:
        bev, _, _, motion = model._encode(inputs)
        logits = model._decode(bev, motion)[0]
    finally:
        h1.remove()
        h2.remove()
    if len(pairs) != 3 or len(depths) != 3 or logits.ndim != 4 or logits.size(-1) != 18:
        raise ValueError('Expected three Next observations and one 18-class volume')
    return logits, torch.stack(pairs), torch.stack(depths)


def truth(info, device):
    with np.load(Path(info['occ_path'])/'labels.npz', allow_pickle=False) as f:
        return (torch.as_tensor(f['semantics'], device=device).long(),
                torch.as_tensor(f['mask_camera'], device=device).bool())


def collect_train(inputs, pair, gt, seen, grid):
    ijk = torch.nonzero(seen & ((gt == 11) | (gt == 13)))
    target = gt[tuple(ijk.T)] == 13
    fraction = probe.local_fraction(ijk[:, :2], target, (gt.size(1), gt.size(0)))
    rays, camera = geometry(ijk, grid, gt.size(-1), inputs)
    for view in range(pair.size(1)):
        mask = camera == view
        ids = cam.cell_indices(rays[:, view, mask, :2], pair.shape[-2:])
        yield (cam.patches(pair[:, view], ids).cpu(), target[mask].cpu(), fraction[mask].cpu())


@torch.no_grad()
def observations(inputs, logits, pair, depth, grid, models):
    """Score only the original predictions in the two-class decision set."""
    old = logits.argmax(-1)
    ijk = torch.nonzero((old == 11) | (old == 13))
    if not len(ijk):
        return
    rays, camera = geometry(ijk, grid, old.size(-1), inputs)
    for view in range(pair.size(1)):
        mask = camera == view
        key = tuple(ijk[mask].T)
        points = rays[:, view, mask]
        if points.size(1) == 0:
            continue
        ids = cam.cell_indices(points[..., :2], pair.shape[-2:])
        support = cam.depth_support(depth[:, view], points)
        weight = support.max(0).values
        current = ids[:1].expand_as(ids)
        maps = pair[:, view]
        score = cam.evidence(maps, ids, models['history'])
        observed = dict(aligned=score*weight, current_depth=score*support[0],
                        single=cam.evidence(maps[:1].expand_as(maps), current, models['single'])*weight,
                        regular=cam.evidence(maps, ids, models['regular'])*weight,
                        ignore_pose=cam.evidence(maps, current, models['history'])*weight)
        gap = logits[..., 11][key].float()-logits[..., 13][key].float()
        observed['exchange'] = cam.evidence(maps, ids, models['exchange'])*weight
        normalized, supported = cam.relative_pair(maps)
        relative = cam.evidence(normalized, ids, models['exchange'])
        yield key, gap, weight, observed, (relative, supported)


METHODS = ('aligned', 'single', 'regular', 'exchange')


@torch.no_grad()
def predictions(inputs, logits, pair, depth, grid, models, settings=None):
    old = logits.argmax(-1)
    result = dict(original=old)
    for name in (*METHODS, 'current_depth', 'ignore_pose'):
        result[name] = old.clone()
    for name in settings or {}:
        result[name+'_joint'] = old.clone()
    if settings and 'exchange' in settings:
        result['exchange_relative'] = old.clone()
    for key, gap, weight, observed, relative in observations(inputs, logits, pair, depth, grid, models):
        for name, raw in observed.items():
            result[name][key] = cam.classify(old[key], gap, raw, 4.)
        for name, (gain, offset) in (settings or {}).items():
            result[name+'_joint'][key] = cam.classify(old[key], gap, observed[name]+offset*weight, gain)
            if name == 'exchange':
                raw, supported = relative
                corrected = weight*(raw+offset)*supported
                result['exchange_relative'][key] = cam.classify(old[key], gap, corrected, gain)
    return result


@torch.no_grad()
def calibration_rows(inputs, logits, pair, depth, grid, models, gt, seen):
    """Collect sufficient statistics only on the reserved training scenes."""
    valid = seen & (gt >= 0) & (gt < 18)
    ijk = torch.nonzero(valid & ((gt == 11) | (gt == 13)))
    minority = torch.zeros_like(seen)
    y = gt[tuple(ijk.T)]
    minority[tuple(ijk.T)] = probe.local_fraction(ijk[:, :2], y == 13, (gt.size(1), gt.size(0))) < .5
    parts = []
    for key, gap, weight, values, _ in observations(inputs, logits, pair, depth, grid, models):
        x = [gap, weight, gt[key].float(), minority[key].float(), *[values[k] for k in METHODS]]
        parts.append(torch.stack(x, 1)[valid[key]].cpu())
    return torch.cat(parts) if parts else torch.empty(0, 4+len(METHODS))


def calibrate(rows, hist):
    """Require nondecreasing recall for both classes, overall and as local minorities."""
    gap, w, gt, minority = rows[:, :4].T
    road, walk = gt == 11, gt == 13
    columns = torch.stack([torch.ones_like(road), road, walk, road & minority.bool(),
                           walk & minority.bool()], 1).float()
    tp = np.diag(hist)
    union = hist.sum(0)+hist.sum(1)-tp
    def score(total, r, s):
        return ((tp[11]-r)/max(1., union[11]-total+r)
                + (tp[13]+s)/max(1., union[13]+total-s))
    choices = {}
    for k, name in enumerate(METHODS):
        best, choices[name] = score(0, 0, 0), (0., 0.)
        for gain in (.5, 1., 2., 4., 8.):
            for j in range(17):
                offset = j/4.
                new_gap = gap-gain*(rows[:, k+4]+offset*w)
                original = gap < 0
                new = torch.where(new_gap == 0, original, new_gap < 0)
                total, r, s, rare_r, rare_s = ((new.float()-original.float()) @ columns).tolist()
                if max(r, -s, rare_r, -rare_s) > 0:
                    continue
                utility = score(total, r, s)
                if utility > best:
                    best, choices[name] = utility, (gain, offset)
    return choices


def evaluate(gt, seen, outputs):
    """Use the camera mask only when scoring. Report counts for local minorities too."""
    valid = seen & (gt >= 0) & (gt < 18)
    ijk = torch.nonzero(valid & ((gt == 11) | (gt == 13)))
    y = gt[tuple(ijk.T)]
    local = probe.local_fraction(ijk[:, :2], y == 13, (gt.size(1), gt.size(0)))
    rows = {}
    for name, labels in outputs.items():
        h = torch.bincount(gt[valid]*18+labels[valid], minlength=324).reshape(18, 18)
        pred = labels[tuple(ijk.T)]
        counts = []
        for cls in (11, 13):
            selected = (y == cls) & (local < .5)
            counts.append(torch.stack((selected.sum(), (selected & (pred == y)).sum())))
        rows[name] = h.cpu().numpy()
        rows[name+'_minority'] = torch.stack(counts).cpu().numpy()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--config', default='projects/configs/priorocc/priorocc-4d-next-balanced.py')
    ap.add_argument('--fit', type=int, default=48)
    ap.add_argument('--calibrate', type=int, default=24)
    ap.add_argument('--test', type=int, default=64)
    ap.add_argument('--seed', type=int, default=51)
    args = ap.parse_args()
    if min(args.fit, args.calibrate) < 1 or args.output.suffix != '.npz':
        ap.error('Use positive fit and calibration sizes and a .npz output')
    sys.path.insert(0, str(probe.ROOT))
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    import projects.mmdet3d_plugin  # noqa: F401

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    if model.prior_registration is not None or not model.img_view_transformer.center_bins:
        raise ValueError('Use unregistered Next priors and centred depth bins')
    if not model.direct_prior or getattr(model, 'ground_policy', None):
        raise ValueError('Use intact direct priors without another ground decision')
    model.cuda().eval()
    grid = cfg.grid_config

    def dataset(path):
        return build_dataset(dict(cfg.data.test, test_mode=True, ann_file=path))

    train = dataset(cfg.data.train.ann_file)
    val = dataset(cfg.data.val.ann_file)
    selected = sample_indices(train.data_infos, args.fit+args.calibrate, args.seed)
    fit, cal = selected[:args.fit], selected[args.fit:]
    test = sample_indices(val.data_infos, args.test, args.seed)
    if {train.data_infos[i]['scene_token'] for i in selected} & {val.data_infos[i]['scene_token'] for i in test}:
        raise ValueError('Overlapping training and validation scenes')

    def forward(sample):
        bundle = sample['img_inputs']
        if len(bundle) != 1:
            raise ValueError('Expected a single inference augmentation')
        inputs = [x.unsqueeze(0).cuda() for x in bundle[0]]
        return inputs, read(model, inputs)

    samples = []
    for i in fit:
        inputs, (_, pair, _) = forward(train[i])
        gt, visible = truth(train.data_infos[i], pair.device)
        samples.extend(collect_train(inputs, pair, gt, visible, grid))
    train_set = tuple(torch.cat(parts) for parts in zip(*samples))
    del samples
    torch.set_num_threads(1)
    models = {name: probe.fit(train_set, args.seed, mode=name).cuda()
              for name in ('history', 'single', 'regular', 'exchange')}
    del train_set
    parts = []
    hist = np.zeros((18, 18), dtype=np.int64)
    for i in cal:
        inputs, (logits, pair, depth) = forward(train[i])
        gt, visible = truth(train.data_infos[i], pair.device)
        parts.append(calibration_rows(inputs, logits, pair, depth, grid, models, gt, visible))
        hist += evaluate(gt, visible, {'old': logits.argmax(-1)})['old']
    choices = calibrate(torch.cat(parts), hist)
    del parts
    print('Calibration (gain, offset)', choices)
    records = []
    for i in test:
        inputs, (logits, pair, depth) = forward(val[i])
        output = predictions(inputs, logits, pair, depth, grid, models, choices)
        gt, visible = truth(val.data_infos[i], pair.device)
        records.append(evaluate(gt, visible, output))
    counts = {k: np.stack([rec[k] for rec in records]) for k in records[0]}
    np.savez(args.output, fit=fit, calibration=cal, test=test, seed=args.seed,
             methods=list(choices), settings=list(choices.values()), **counts)
    for name in output:
        h = counts[name].sum(0)
        tp = np.diag(h)
        union = h.sum(0)+h.sum(1)-tp
        iou = np.divide(100*tp, union, out=np.full(18, np.nan), where=union > 0)
        print(name, 'mIoU', np.nanmean(iou[:17]), 'road', iou[11], 'sidewalk', iou[13],
              'minority counts', counts[name+'_minority'].sum(0).tolist())


if __name__ == '__main__':
    main()
