"""Fold-5 training scenes only. Probe causal velocities at matched source pillars.

The frozen student has seen all six scenes. The small scoring head is fitted on
five and applied to the sixth. No GT class, box, status, timestamp, absolute
location, or neighboring query list is an input feature for this head.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_history_cdf as cdf
from tools.eval import probe_source_motion as old

bench = old.bench
WIDTH = 27
SPEEDS = (1.2, 2.4, 4.8, 7.2, 9.6, 12., 15.6)
EPOCHS = 20
STEP = old.motion.STEP
CACHE = Path('work_dirs/v86_rgb.pt')
GEOMETRY = Path('work_dirs/v109_geometry')
MODEL = 'Real_v109_both'
REFIT = {'bev_only': 'no_camera', 'without_prior': 'no_prior', 'without_context': 'no_context'}


def velocities():
    angle = torch.arange(12, dtype=torch.float64) * (np.pi / 12)
    unit = torch.stack([angle.cos(), angle.sin()], 1).float()
    dirs = torch.cat([unit, -unit], 0)
    return torch.cat([torch.zeros(1, 2)] + [s * dirs for s in SPEEDS])


def spatial_median(prob, v):
    """Minimize posterior expected Euclidean endpoint error, including a point mass at 0."""
    if not torch.isfinite(prob).all():
        raise ValueError('Nonfinite velocity posterior')
    force = prob @ F.normalize(v, dim=1)
    still = force.norm(dim=1) <= prob[:, 0]
    estimate = prob @ v
    estimate[still] = 0.
    # The subgradient test above handles the exact static solution. Use
    # regularized Weiszfeld iterations on the remaining cases.
    p, z = prob[~still], estimate[~still]
    if len(z):
        for _ in range(24):
            dist = torch.cdist(z, v, compute_mode='donot_use_mm_for_euclid_dist')
            w = p / dist.clamp_min(1.e-5)
            z = (w @ v) / w.sum(1, keepdim=True)
        estimate[~still] = z
    return estimate


def descriptor(columns, context, logits, s2e, intrinsics):
    """Four BEV channels, two pre-lift scores, projected appearance, and a domain mask."""
    pooled = [F.avg_pool2d(columns[:, :2], k, 1, k // 2) for k in (3, 9)]
    axis = (np.arange(200) + .5) * STEP - 40.
    x, y = np.meshgrid(axis, axis, indexing='xy')
    xyz = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3)
    ids, rays, _ = cdf.project(xyz, s2e, intrinsics)
    # As in v10.2 this tests field of view only. No GT depth or visibility.
    q = logits.softmax(1)[:, [4, 7]]
    context = context - context.mean((0, 2, 3), keepdim=True)
    camera = torch.cat([q, F.normalize(context, dim=1)], 1)
    flat = camera.permute(0, 2, 3, 1).reshape(-1, camera.shape[1])
    proj = flat.new_zeros(len(xyz), camera.shape[1])
    sites = torch.as_tensor(ids)
    proj.index_add_(0, sites, flat[rays])
    proj /= torch.bincount(sites, minlength=len(xyz))[:, None].clamp_min(1)
    proj = proj.T.reshape(1, -1, 200, 200)
    sem = torch.cat([*pooled, proj[:, :2]], 1).clamp_min(0.).sqrt()
    return torch.cat([sem, proj[:, 2:], torch.ones_like(sem[:, :1])], 1)


def volume(now, history, xy, v):
    """For each site x, score origins y=x-v*dt separately at up to two past times.

    Each lag has semantic support now(x), then(y), entry now(x)-then(x)
    and departure then(y)-now(y), two cosines and an observation mask.
    Grid order is YX, query vectors are XY. A missing lag casts no vote.
    """
    _, _, h, w = now.shape
    out = now.new_zeros(len(xy), len(v), 2 * WIDTH)
    last = 0.
    if len(history) > 2:
        raise ValueError('At most two preceding frames')
    for lag, (aligned, dt) in enumerate(history):
        if not last < dt < 2.:
            raise ValueError('Require increasing elapsed times to past observations')
        last = dt
        src = xy[:, None] - v[None] * (dt / STEP)
        grid = (src + .5) * now.new_tensor([2. / w, 2. / h]) - 1.
        sample = F.grid_sample(torch.cat([now, aligned], 1), grid[None], align_corners=False)
        a, b = sample[0].permute(1, 2, 0).chunk(2, -1)
        here, still = a[:, :1], b[:, :1]
        ok = (still[..., -1:] > .999) & (b[..., -1:] > .999) & (a[..., -1:] > .999)
        cosine = F.cosine_similarity(here[..., 6:-1], b[..., 6:-1], dim=-1)[..., None]
        pair = torch.cat([here[..., :6].expand_as(b[..., :6]), b[..., :6],
                          (here[..., :6] - still[..., :6]).expand_as(b[..., :6]),
                          b[..., :6] - a[..., :6], cosine[:, :1].expand_as(cosine),
                          cosine, ok.float()], -1)
        out[:, :, lag * WIDTH:(lag + 1) * WIDTH] = pair * ok
    return out


class Scorer(nn.Module):
    """A common scalar score for all directions. Static has its own prior mass."""
    def __init__(self, v):
        super().__init__()
        speed = v.norm(dim=1)
        self.register_buffer('cue', torch.stack((speed / max(SPEEDS), (speed == 0).float()), 1))
        self.net = nn.Sequential(nn.Linear(2 * WIDTH + 2, 24), nn.SiLU(), nn.Linear(24, 1))

    def logits(self, x):
        inp = torch.cat([x, self.cue[None].expand(len(x), -1, -1)], 2)
        score = self.net(inp).squeeze(-1)
        score = score + self.cue[None, :, 1] * np.log(len(self.cue) - 1)
        # Always allow the static fallback. A historical crop boundary is
        # neither a disappearance signal nor a license to move the pillar.
        valid = (x[..., WIDTH - 1] > 0.) | (self.cue[None, :, 1] > 0.)
        return score.masked_fill(~valid, -1.e4)

    def forward(self, x):
        return self.logits(x).softmax(1)


def fit(x, meta, held, v, lags, epochs=EPOCHS, intervention=None):
    """Draw one pillar per training instance-frame per epoch; no held-out targets."""
    train = np.array([j for j, r in enumerate(meta) if r['scene'] != held])
    if len(train) == 0 or len(train) == len(meta):
        raise ValueError('Need both fit and held-out scenes')
    counts = np.array([r['pillars'] for r in meta])
    starts = (np.cumsum(counts) - counts)[train]
    target = torch.tensor([[meta[j]['vx'], meta[j]['vy']] for j in train], dtype=v.dtype)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Scorer(v)
    opt = torch.optim.Adam(model.parameters(), lr=.006)
    dist = torch.cdist(target, v)
    for _ in range(epochs):
        sample = starts + rng.integers(counts[train])
        order = rng.permutation(len(train))
        for start in range(0, len(train), 128):
            idx = order[start:start + 128]
            batch = x[sample[idx]].float()
            if lags == 1:
                batch[:, :, WIDTH:] = 0.
            if intervention is not None:
                batch = ablate(batch, intervention)
            score = model.logits(batch)
            # Select the closest observable velocity when an origin is clipped.
            label = dist[idx].masked_fill(score.detach() < -1.e3, torch.inf).argmin(1)
            loss = F.cross_entropy(score, label)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def subsets(r):
    yield 'all'
    yield 'slow_ego' if r['slow_ego'] else 'other_ego'
    if (r['slow_ego'] and r['status'] == 'moving' and not r['subcell']
            and abs(r['vy']) > abs(r['vx'])):
        yield 'crossing'


def score(meta, predictions, seed):
    counts = np.array([r['pillars'] for r in meta])
    group = np.repeat(np.arange(len(meta)), counts)
    target = np.array([[r['vx'], r['vy']] for r in meta])[group]
    dt = np.array([r['dt'] for r in meta])[group]
    buckets = defaultdict(list)
    for j, r in enumerate(meta):
        for scene in ('all', r['scene']):
            for subset in subsets(r):
                buckets[scene, subset, r['category'], r['status']].append(j)
    for method, pred in predictions.items():
        if pred.shape != target.shape or not np.isfinite(pred).all():
            raise ValueError('Invalid pillar predictions')
        metrics = old.metrics(pred.astype(float), target, dt)
        metrics['zero_pct'] = 100. * (metrics['pred_speed_mps'] < 1.e-6)
        means = {k: np.bincount(group, weights=val) / counts for k, val in metrics.items()}
        for (scene, subset, category, status), idx in sorted(buckets.items()):
            row = {k: float(val[idx].mean()) for k, val in means.items()}
            if status != 'moving':
                row['angle_deg'] = None
            yield dict(seed=seed, method=method, scene=scene, subset=subset, category=category,
                       status=status, tracks=len({meta[j]['track_id'] for j in idx}),
                       track_frames=len(idx), pillars=counts[idx].sum(), **row)


def forecast(meta, predictions, ids, anchors, strata, seed):
    """Post hoc only. Use a nominal step, actual center shifts in the anchor's
    axes and no future ego pose. A stopped object can subsequently move.
    """
    start = {ids[j]: j for j in anchors}
    counts = np.array([r['pillars'] for r in meta])
    offsets = counts.cumsum() - counts
    buckets = defaultdict(list)
    for n, r in enumerate(meta):
        if r['frame'] in start:
            for scene in ('all', r['scene']):
                for subset in subsets(r):
                    buckets[scene, subset, r['category'], r['status']].append(n)
    for k in range(1, 5):
        truth = np.zeros((len(meta), 2))
        matched = np.zeros(len(meta), dtype=bool)
        for n, r in enumerate(meta):
            i, track = r['frame'], r['track_id']
            if i not in start:
                continue
            target = strata.box[ids[start[i] + k]].get(track)
            if target is None:
                continue
            delta = np.asarray(target['translation']) - strata.box[i][track]['translation']
            truth[n] = (delta @ strata.pose[i][:3, :3])[:2]
            matched[n] = True
        full = np.repeat(truth, counts, axis=0)
        for method, pred in predictions.items():
            shift = pred.astype(float) * (.5 * k)
            errors = np.stack([np.linalg.norm(x, axis=1) for x in (shift-full, shift+full, full)], 1)
            per_frame = np.add.reduceat(errors, offsets, axis=0) / counts[:, None]
            for (scene, subset, category, status), idx in sorted(buckets.items()):
                valid = [n for n in idx if matched[n]]
                if valid:
                    epe, reverse, static = per_frame[valid].mean(0)
                    yield dict(seed=seed, method=method, scene=scene, subset=subset, category=category,
                               status=status, step=k, eligible=len(idx), track_frames=len(valid),
                               tracks=len({meta[n]['track_id'] for n in valid}),
                               epe_m=epe, reverse_epe_m=reverse, static_epe_m=static)


def align_history(history, t, delta):
    """History is newest first. Each transform maps its predecessor to that frame."""
    aligned = []
    for frame, stamp, prev_to_frame in history:
        aligned.append((bench.warp_bev_se3(frame, delta), t - stamp))
        delta = delta @ prev_to_frame
    return aligned


def ablate(x, mode):
    out = x.clone()
    if mode in ('no_camera', 'no_prior', 'no_context'):
        # Preserve the BEV summaries from the original frozen RGB student.
        view = out.unflatten(-1, (2, WIDTH))
        if mode != 'no_context':
            view[..., [4, 5, 10, 11, 16, 17, 22, 23]] = 0.
        if mode != 'no_prior':
            view[..., 24:26] = 0.
    elif mode == 'drop_older':
        out[..., WIDTH:] = 0.
    else:
        raise ValueError(mode)
    return out


def sites(pack, ids, records, strata):
    times = old.paths.frame_times(pack)
    meta, xy = [], {}
    missing = 0
    for p, i in zip(ids, ids[1:]):
        scene = records[i]['scene']
        if records[p]['scene'] != scene:
            continue
        delta = pack['prev2cur'][i].numpy()
        np.testing.assert_allclose(delta, records[i]['prev_to_cur'], atol=1.e-4)
        points = []
        for pts, info in old.sites(strata, p, i, times[i] - times[p], scene):
            if pts is None:
                missing += 1
                continue
            info['slow_ego'] = int(np.linalg.norm(delta[:2, 3]) < STEP)
            meta.append(info)
            points.append(pts)
        xy[i] = torch.as_tensor(np.concatenate(points)) if points else torch.empty((0, 2), dtype=torch.long)
    if len(xy) != 236 or len(meta) != 4336:
        raise ValueError('Unexpected fold-5 training pairs or track-frame support')
    return times, meta, xy, missing


@torch.no_grad()
def extract(model, pack, ids, times, xy, v):
    """Only the pillar query addresses pass from the evaluator to the predictor."""
    basis = old.stencil('cpu')
    total = sum(map(len, xy.values()))
    x = torch.empty((total, len(v), 2 * WIDTH), dtype=torch.float16)
    ridge = []
    offset = 0
    start = time.monotonic()
    history, previous = [], None
    for j, i in enumerate(ids):
        if not j or pack['scenes'][i] != pack['scenes'][ids[j-1]]:
            history, previous = [], None
            print('extract', pack['scenes'][i], j, offset, round(time.monotonic()-start, 1), flush=True)
        if bool(history) != bool(pack['has_prev'][i]):
            raise ValueError('Nonconsecutive training sequence')
        s2e, intrinsics = pack['s2e'][i], pack['K'][i]
        feat = pack['feats'][i].float()
        pts = bench.make_frustum_ego(s2e, intrinsics, 'cpu')
        logits = model.forward_frame(feat, None, pts)[0]
        columns = old.columns(logits[0].softmax(-1).half())
        del logits
        ctx = model.depth_conv(feat)[:, bench.D_BINS:]
        now = descriptor(columns, ctx, model.lifter.s_vis(ctx), s2e, intrinsics)
        delta = pack['prev2cur'][i]
        if history and len(xy[i]):
            aligned = align_history(history, times[i], delta)
            before, valid = old.align(previous, delta)
            for query in xy[i].split(256):
                block = volume(now, aligned, query, v)
                if not torch.isfinite(block).all():
                    raise ValueError('Nonfinite candidate evidence')
                x[offset:offset+len(query)] = block.half()
                offset += len(query)
                ridge.append(old.features(columns, before, valid, query, basis))
        history = [(now, times[i], delta)] + history[:1]
        previous = columns
    if offset != total:
        raise ValueError('Missing queries')
    return x, torch.cat(ridge)


def crossfit(x, ridge, meta, v):
    scenes = np.repeat([r['scene'] for r in meta], [r['pillars'] for r in meta])
    if len(scenes) != len(x) or len(set(scenes)) != 6:
        raise ValueError('Need all fold-5 training scenes')
    baseline, weights = old.crossfit(ridge, meta)
    result = dict(ridge_current=baseline[:, 0], ridge_history=baseline[:, 1])
    for method in ('pair', 'triple_mean', 'triple', 'no_camera', 'drop_older', *REFIT):
        result[method] = np.full((len(x), 2), np.nan, dtype=np.float32)
    for scene in sorted(set(scenes)):
        started = time.monotonic()
        for name in ('pair', 'triple', *REFIT):
            lags = 1 if name == 'pair' else 2
            head = fit(x, meta, scene, v, lags, intervention=REFIT.get(name))
            weights[scene][name] = {k: y.tolist() for k, y in head.named_parameters()}
            with torch.no_grad():
                for idx in torch.from_numpy(np.flatnonzero(scenes == scene)).split(512):
                    features = x[idx].float()
                    if lags == 1:
                        features[..., WIDTH:] = 0.
                    if name in REFIT:
                        features = ablate(features, REFIT[name])
                    p = head(features)
                    result[name][idx.numpy()] = spatial_median(p, v).numpy()
                    if name == 'triple':
                        result['triple_mean'][idx.numpy()] = (p @ v).numpy()
                        for intervention in ('no_camera', 'drop_older'):
                            p = head(ablate(features, intervention))
                            result[intervention][idx.numpy()] = spatial_median(p, v).numpy()
            print('scored', scene, name, round(time.monotonic()-started, 1), flush=True)
    return result, weights


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def write_csv(path, rows):
    rows = list(rows)
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(seed, out):
    start = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Set CUDA_VISIBLE_DEVICES=-1 to run this CPU-only probe')
    torch.set_num_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    pack = bench.input_cache(CACHE, mmap=True)
    records, ids, anchors, strata = old.support.train_data()
    train, dev = bench.scene_split(pack['scenes'], 5)
    info = json.loads((GEOMETRY / 'run.json').read_text())
    path = GEOMETRY / f'{MODEL}_{seed}.pth'
    bench.verify_fold(path, 5)
    if (ids != train or train != info['train'] or dev != info['val']
            or set(train) & set(dev) or len(train) != 242
            or {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)
            or pack['gt_paths'] != [r['gt_path'] for r in records]
            or pack['scenes'] != [r['scene'] for r in records]
            or CACHE.resolve() != Path(info['args']['cache']).resolve()
            or digest(path) != info['checkpoints'][path.name]):
        raise ValueError('Expected the matched RGB-only v10.9 student and fold-5 training scenes')
    times, meta, xy, missing = sites(pack, ids, records, strata)
    strata.labels.clear()
    strata.masks.clear()
    strata.cache.clear()
    del records
    v = velocities()
    model = bench.RealV7BenchModel(MODEL, pack['depth_w'], pack['depth_b']).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    files = [path, CACHE, GEOMETRY / 'run.json', Path(__file__), Path(old.__file__),
             Path(bench.__file__), Path(old.motion.__file__), Path(cdf.__file__)]
    protocol = dict(seed=seed, fold=5, train=train, pairs=len(xy), missing_previous_box=missing,
                    scenes=sorted(set(r['scene'] for r in meta)), epochs=EPOCHS, speeds_mps=SPEEDS,
                    directions=24, pillar_step_m=STEP, probe_seed=0, argv=sys.argv,
                    python=sys.version, numpy=np.__version__, torch=torch.__version__, device='cpu',
                    threads=torch.get_num_threads(), hashes={str(p): digest(p) for p in files},
                    support='Visible matched pillars. Equal track-frame weight. Future boxes only score forecast.csv.',
                    forecast='Nominal 0.5 s steps, 206 legal anchors, target expressed in anchor axes.',
                    exploratory_refit=REFIT,
                    scope='Training scenes only. Leave one scene out for the velocity heads only.')
    out.mkdir(exist_ok=False, parents=True)
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'tracks.json', meta)
    print('seed', seed, 'tracks x frames', len(meta), 'pillars', sum(map(len, xy.values())), flush=True)
    x, ridge = extract(model, pack, ids, times, xy, v)
    print('features ready', round(time.monotonic()-start, 1), flush=True)
    predictions, weights = crossfit(x, ridge, meta, v)
    rows = list(score(meta, predictions, seed))
    write_json(out / 'weights.json', weights)
    np.savez_compressed(out / 'pillars.npz', xy=torch.cat(list(xy.values())).numpy(), **predictions)
    write_csv(out / 'summary.csv', rows)
    write_csv(out / 'forecast.csv', forecast(meta, predictions, ids, anchors, strata, seed))
    for row in rows:
        if row['scene'] == row['subset'] == 'all':
            print(row['method'], row['category'], row['status'],
                  *(round(row[key], 4) for key in ('epe_mps', 'reverse_epe_mps', 'move_pct')))
    print('seconds', round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.out)
