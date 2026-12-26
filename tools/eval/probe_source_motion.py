"""Cross-scene probe of source-column motion, not an occupancy forecast.

Frozen RGB students have seen all six train scenes. Only the velocity readout
is leave-one-scene-out. GT chooses supervision/evaluation sites and targets.
Every site's prediction is independent of the other selected sites.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_evidence as ev
from tools.eval import forecast_paths as paths

bench, motion, support = ev.bench, ev.motion, ev.support
RADII = (1, 2, 4, 6, 8, 10, 12, 14, 16)
RIDGE = .01
METHODS = ('current', 'history')


def stencil(device):
    """Symmetric XY displacement candidates and their odd first moments."""
    axis = torch.tensor([*[-r for r in reversed(RADII)], 0, *RADII], device=device)
    d = torch.cartesian_prod(axis, axis)
    d = d[d.abs().sum(1) > 0]
    unit = F.normalize(d.float(), dim=1)
    ring = d.abs().amax(1)[None] == torch.tensor(RADII, device=device)[:, None]
    weights = ring.float() / ring.sum(1, keepdim=True)
    return d, (unit.T[:, None] * weights[None]).flatten(0, 1)


def columns(prob):
    """XYZC -> one 3-channel YX image. No true class is provided to the probe."""
    values = prob[..., [4, 7, 17]].float()
    peak = values[..., :2].amax(2)
    occupied = 1. - values[..., 2:].amin(2)
    return torch.cat([peak, occupied], -1).permute(2, 1, 0)[None].contiguous()


def align(old, delta):
    """Resample previous YX columns in anchor axes using measured odometry."""
    one = torch.ones_like(old[:, :1])
    out = bench.warp_bev_se3(torch.cat([old, one], 1), torch.as_tensor(delta))
    return out[:, :3], out[:, 3:] > .999


def features(now, before, valid, xy, basis):
    """Inputs contain no absolute XY, box, track, direction or timestamp features.

    For displacement d the prior patch is queried at x-d. Both hypotheses
    use the same patch moments. Current-only substitutes self-correlation.
    Drop an offset AND its reverse if either patch is incomplete.
    """
    d, moment = basis
    _, _, h, w = now.shape
    patch = F.unfold(torch.cat([now, before], 0), 3, padding=1)
    patch = patch.transpose(1, 2).reshape(2, h*w, 3, 9).contiguous()
    center = xy[:, 1] * w + xy[:, 0]
    query = patch[0, center][:, None]
    gate = torch.cat([torch.ones_like(query[:, 0, :1, 4]), query[:, 0, :2, 4]], 1)
    source = xy[:, None] - d[None]
    x, y = source.unbind(-1)
    ok = (x > 0) & (x < w-1) & (y > 0) & (y < h-1)
    src = (y*w + x).clamp(0, h*w-1)
    valid_patch = F.avg_pool2d(valid.float(), 3, 1, padding=1).flatten() > .999
    here = patch[0, src]
    context = here.mean(-1)
    result = []
    for j in range(2):
        allowed = ok if j == 0 else (ok & valid_patch[src])
        allowed = allowed & allowed.flip(1)
        sample = here if j == 0 else patch[1, src]
        dot = (query * sample).mean(-1)
        mismatch = (query - sample).square().mean(-1)
        raw = torch.cat([context, dot, mismatch], -1) * allowed[:, :, None]
        vec = (moment @ raw).reshape(len(xy), 2, -1)
        result.append((vec[:, :, :, None] * gate[:, None, None]).flatten(2))
    return torch.stack(result, 1)


def sites(strata, p, i, gap, scene):
    """Select old/current matched instances, including old camera-mask dropouts."""
    if not .1 < gap < 1.:
        raise ValueError('Invalid elapsed time')
    previous = strata.tracks(p)
    for track, (ids, _) in strata.tracks(i).items():
        old = strata.box[p].get(track)
        new = strata.box[i][track]
        if not new['status']:
            continue
        if old is None:
            yield None, None
            continue
        xy = np.unique(np.stack(np.unravel_index(ids, support.SHAPE)[:2], 1), axis=0)
        cur = support.local(new['translation'], strata.pose[i])
        past = support.local(old['translation'], strata.pose[i])
        shift = (cur - past)[:2]
        moving = new['status'] == 'moving'
        target = shift / gap if moving else np.zeros(2)
        meta = dict(scene=scene, frame=i, track_id=track, category=new['class_id'], status=new['status'],
                    pillars=len(xy), old_visible=int(track in previous), dt=gap,
                    dx_m=shift[0], dy_m=shift[1], vx=target[0], vy=target[1],
                    in_range=int(np.abs(shift).max() <= RADII[-1] * motion.STEP),
                    subcell=int(np.linalg.norm(shift) < motion.STEP))
        yield xy, meta


@torch.no_grad()
def extract(model, pack, records, ids, strata):
    times = paths.frame_times(pack)
    basis = stencil('cuda')
    features_all, metadata = [], []
    pairs = missing = 0
    for j, (past, current), delta in paths.observations(model, pack, ids):
        if not j or records[ids[j-1]]['scene'] != records[ids[j]]['scene']:
            continue
        p, i = ids[j-1:j+1]
        np.testing.assert_allclose(delta, records[i]['prev_to_cur'], atol=1e-4)
        pairs += 1
        points = []
        for xy, meta in sites(strata, p, i, times[i]-times[p], records[i]['scene']):
            if meta is None:
                missing += 1
            else:
                points.append(xy)
                metadata.append(meta)
        if points:
            now = columns(current)
            before, valid = align(columns(past), delta)
            index = torch.as_tensor(np.concatenate(points), device=now.device)
            for chunk in index.split(512):
                features_all.append(features(now, before, valid, chunk, basis))
    if pairs != 236 or not features_all:
        raise ValueError('Expected 236 train pairs and nonempty tracks')
    return torch.cat(features_all), metadata, missing


def fit(x, y, w):
    """One scalar per vector channel, tied over XY, no intercept or heading bias.

    x is [pillars,2,F], y is [pillars,2]. Normalize RMS on fit scenes alone.
    """
    a = x.flatten(0, 1)
    b = y.reshape(-1, 1)
    w = (w / (2 * w.sum())).repeat_interleave(2)[:, None]
    cov = a.T @ (a * w)
    rhs = a.T @ (b * w)
    reg = RIDGE * cov.diag().clamp_min(1.e-10)
    return torch.linalg.solve(cov.double() + torch.diag(reg.double()), rhs.double()).flatten().to(x.dtype)


@torch.no_grad()
def crossfit(x, metadata):
    """Hold out the whole scene, including every observation of every track."""
    counts = np.array([r['pillars'] for r in metadata])
    groups = np.repeat(np.arange(len(metadata)), counts)
    scenes = np.array([r['scene'] for r in metadata])
    if len(groups) != len(x) or len(set(scenes)) < 2:
        raise ValueError('Need aligned source columns from multiple scenes')
    target = np.array([[r['vx'], r['vy']] for r in metadata])
    y = torch.as_tensor(target[groups], dtype=x.dtype, device=x.device)
    weight = torch.as_tensor(1. / counts[groups], dtype=x.dtype, device=x.device)
    pred = x.new_empty(x.shape[:3])
    params = {}
    for scene in sorted(set(scenes)):
        test = scenes[groups] == scene
        train_idx = torch.as_tensor(np.flatnonzero(~test), device=x.device)
        test_idx = torch.as_tensor(np.flatnonzero(test), device=x.device)
        params[scene] = {}
        for m, method in enumerate(METHODS):
            coef = fit(x[train_idx, m], y[train_idx], weight[train_idx])
            pred[test_idx, m] = x[test_idx, m] @ coef
            params[scene][method] = coef.tolist()
    if not torch.isfinite(pred).all():
        raise ValueError('Nonfinite velocity estimates')
    return pred.cpu().numpy(), params


def metrics(pred, target, gap):
    """Pointwise scores. A tie counts as half a win. No averaging of GT-box velocities."""
    norm = lambda x: np.linalg.norm(x, axis=1)
    speed, truth = norm(pred), norm(target)
    error, reverse = norm(pred - target), norm(-pred - target)
    def win(a, b):
        return 100. * (a < b) + 50. * (a == b)
    denom = speed * truth
    cos = np.divide((pred * target).sum(1), denom, out=np.zeros_like(denom), where=denom > 1.e-8)
    return dict(speed_mps=truth, pred_speed_mps=speed, speed_mae_mps=np.abs(speed-truth),
                epe_mps=error, reverse_epe_mps=reverse, static_epe_mps=truth,
                forward_vs_static_pct=win(error, truth), reverse_vs_static_pct=win(reverse, truth),
                forward_vs_reverse_pct=win(error, reverse), angle_deg=np.degrees(np.arccos(cos.clip(-1, 1))),
                move_pct=100. * (speed * gap > motion.STEP))


def score(pred, metadata, seed):
    counts = np.array([r['pillars'] for r in metadata])
    groups = np.repeat(np.arange(len(metadata)), counts)
    target = np.array([[r['vx'], r['vy']] for r in metadata])[groups]
    gap = np.array([r['dt'] for r in metadata])[groups]
    for m, method in enumerate(METHODS):
        values = metrics(pred[:, m].astype(float), target, gap)
        means = {k: np.bincount(groups, weights=v) / counts for k, v in values.items()}
        for j, r in enumerate(metadata):
            scores = {k: v[j] for k, v in means.items()}
            if scores['speed_mps'] < 1.e-8:
                scores['angle_deg'] = None
            scores['false_move_pct'] = scores['move_pct'] if r['status'] != 'moving' else None
            yield dict(seed=seed, method=method, **r, **scores)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        subsets = ['all', 'old_seen' if r['old_visible'] else 'old_unseen']
        if r['status'] == 'moving':
            subsets.append('beyond_range' if not r['in_range'] else 'subcell' if r['subcell'] else 'in_range')
        for scene in ('all', r['scene']):
            for subset in subsets:
                groups[r['seed'], scene, r['category'], r['status'], subset, r['method']].append(r)
    for (seed, scene, c, status, subset, method), block in sorted(groups.items()):
        out = dict(seed=seed, scene=scene, category=c, status=status, subset=subset, method=method,
                   tracks=len({r['track_id'] for r in block}), track_frames=len(block),
                   pillars=sum(r['pillars'] for r in block))
        for key in block[0]:
            if key.endswith(('_mps', '_pct', '_deg')):
                values = [r[key] for r in block if r[key] is not None]
                out[key] = float(np.mean(values)) if values else None
        yield out


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records, ids, _, strata = support.train_data()
    pack = torch.load(args.cache, map_location='cpu', weights_only=True)
    scenes = sorted({records[i]['scene'] for i in ids})
    if (len(scenes) != 6 or 'segs' in pack or pack['gt_paths'] != [r['gt_path'] for r in records]
            or pack['scenes'] != [r['scene'] for r in records]):
        raise ValueError('Expected matching v86 RGB-only cache and six train scenes')
    rows, weights, hashes, excluded = [], {}, {}, {}
    for path in args.checkpoints:
        name, sid = path.stem.rsplit('_', 1)
        seed = int(sid)
        info = json.loads((path.parent / 'run.json').read_text())
        if (name != 'Real_v86_surface' or seed in hashes or seed not in (0, 1) or info['train'] != ids
                or info['args']['fold'] != 5 or Path(info['args']['cache']).resolve() != args.cache.resolve()):
            raise ValueError('Expected the v86 surface students trained on fold 5')
        hashes[seed] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval().cuda()
        x, meta, excluded[seed] = extract(model, pack, records, ids, strata)
        pred, weights[seed] = crossfit(x, meta)
        if sorted(weights[seed]) != scenes:
            raise ValueError('Expected six holdouts')
        rows.extend(score(pred, meta, seed))
        print('Scored', path.name, 'track-frames', len(meta), 'pillars', len(x), flush=True)
        del x, model
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / 'summary.csv').open('x', newline='') as f:
        ev.write(f, list(summarize(rows)))
    with gzip.open(args.out / 'tracks.csv.gz', 'xt', newline='') as f:
        ev.write(f, rows)
    protocol = dict(checkpoints=hashes, cache=str(args.cache), scenes=scenes, pairs=236, fold=5,
                    held_out='velocity head only; the RGB occupancy model was trained on all six scenes',
                    missing_previous_box=excluded, ridge=RIDGE, radii_cells=RADII, step_m=motion.STEP,
                    direction='current axes, displacement=current XY minus aligned past XY; past read at x-d',
                    target='matched center difference / measured lidar dt for moving, zero for stationary',
                    selection='unique XY pillars per current visible matched instance, no old visibility requirement',
                    hypothesis='3x3 patch dot and mismatch at 360 offsets, same-time vs aligned past, signed ring moments',
                    weighting='per-pillar losses and errors averaged within track-frame; equal track-frame weights',
                    diagnostic='reverse negates velocity; speed in m/s; false move is >0.4m over measured interval',
                    angle='zero prediction counted 90 degrees, zero targets omitted; ties worth half',
                    scope='history displacement probe only; no future labels, no deployed source selector or mIoU')
    for key, obj in [('protocol', protocol), ('weights', weights)]:
        (args.out / (key + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs=2, type=Path)
    parser.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
