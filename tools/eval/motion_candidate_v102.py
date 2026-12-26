"""Frozen v10.0 train-only probe of source-wise temporal semantic transport.

The predictor sees two frozen RGB student outputs and past ego motion. It is
pointwise in target sites, so we score a uniform sample plus all moving and
stationary test regions without computing dense target logits on CPU.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_history_cdf as cdf, audit_path_motion as motion, forecast_paths as fp

bench = fp.tr.bench
MOBILE = (4, 7)
METHODS = ('current', 'dual', 'fixed_flux', 'transfer', 'reverse', 'unsigned')


def project_prior(q, s2e, K):
    """Mean class support of geometrically valid cameras at torso height.

    These are FOV tests only. Occlusion and metric depth are not inferred
    from a two-dimensional class score. Array order is occupancy [X,Y].
    """
    grid = (np.arange(200) + .5) * .4 - 40
    x, y = np.meshgrid(grid, grid, indexing='ij')
    points = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3)
    ids, rays, _ = cdf.project(points, s2e, K)
    ids, rays = [torch.as_tensor(v, device=q.device) for v in (ids, rays)]
    support = q[:, MOBILE].permute(0, 2, 3, 1).reshape(-1, 2).float()
    counts = torch.bincount(ids, minlength=len(points))
    score = support.new_zeros(len(points), 2).index_add_(0, ids, support[rays])
    return score / counts.clamp_min(1)[:, None], counts > 0


def contrast(now, previous, static):
    """Positive favors unchanged ego coordinates, negative world-static.

    'static' maps a CURRENT pillar to the historical world-static site.
    Missing observations must never provide motion evidence.
    """
    q, valid = now
    if previous is None:
        return torch.zeros_like(q)
    old, seen = previous
    index = static.clamp_min(0).long()
    common = valid & seen & (static >= 0) & seen[index]
    return (torch.minimum(q, old) - torch.minimum(q, old[index])) * common[:, None]


def transfer(r, w):
    """Move current mass between A,C at the same source. Never touch B,D."""
    return w[0] * r.clamp_min(0) + w[2] * r.clamp_max(0)


def predict(heads, obs, table, selected, k, r):
    """Pointwise readout, with no scene, GT, track, box, or status features."""
    x = fp.query(obs, table, selected)
    current = heads['current'].decide(x, k)
    dual = heads['dual']
    baseline = dual.decide(x, k)
    semantic = heads['flux'](x, k)[:, :17].argmax(1)
    fixed = semantic.masked_fill(baseline == 17, 17)
    result = [current, baseline, fixed]
    if k == 0:
        return torch.stack(result + [fixed, fixed, fixed])

    target = selected // obs[1].shape[2]
    origin = table[target, 0].long()
    x = x.float()
    a, b, c, d = (x / x.sum(-1, keepdim=True).clamp_min(1e-8)).unbind(1)[:4]
    w = dual.routes[k].softmax(0)
    bias = dual.bias.exp()
    vote = ((a*w[0]+b*w[1]) + (c*w[2]+d*w[3])) * bias
    mobile = (semantic == 4) | (semantic == 7)
    # The two hypotheses have very different learned source budgets. Their
    # mean transfer is sign-blind even though it is not zero.
    for shift in (transfer(r, w), transfer(-r, w), .5*(w[0]-w[2])*r.abs()):
        # At target y the world source is M^-1 y, the ego source is y.
        # A is zero when the world source lies outside the observed grid.
        change = c[:, MOBILE]*shift[target] - a[:, MOBILE]*shift[origin.clamp_min(0)]
        corrected = vote.clone()
        corrected[:, MOBILE] += change*bias[list(MOBILE)]
        moved = semantic.masked_fill(corrected.argmax(1) == 17, 17)
        result.append(torch.where(mobile, moved, fixed))
    return torch.stack(result)


def load(seed, pack, ids):
    name = f'Real_v100_repair_{seed}'
    meta = json.loads(Path(f'experiment_reports/v100_repair/{name}.json').read_text())
    path = Path(f'work_dirs/v100_geometry/{name}.pth')
    if (meta['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()
            or meta['fold'] != 5 or set(meta['train_scenes']) != {pack['scenes'][i] for i in ids}
            or meta['seed'] != seed or meta['model'] != 'Real_v100_repair'):
        raise ValueError('Weights or train split mismatch')
    fp.check_inputs(meta, pack)
    routes = meta['routes']
    if routes['fixed_flux'] != dict(occupancy=routes['dual'], semantic=routes['flux']):
        raise ValueError('Expected matched dual and fixed_flux heads')
    model = bench.RealV7BenchModel(meta['model'], pack['depth_w'], pack['depth_b']).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    heads = {m: fp.PathHead.restore(m, routes[m]).eval() for m in ('current', 'dual', 'flux')}
    return meta, model, heads


def metric(cm):
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = tp / np.maximum(union, 1)
    geo = cm[:-1, :-1].sum() / max(cm.sum() - cm[-1, -1], 1)
    return dict(miou17=float(100*iou[:17].mean()), geo=float(100*geo),
                car=float(100*iou[4]), pedestrian=float(100*iou[7]))


@torch.inference_mode()
def run(seed):
    start_time = time.monotonic()
    torch.set_num_threads(1)
    pack = bench.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    ids, _ = bench.scene_split(pack['scenes'], 5)
    scenes, anchors = fp.tr.fc.chronology(pack, ids)
    anchors = set(anchors)
    meta, model, heads = load(seed, pack, ids)
    if len(anchors) != meta['train_anchors'] or 'segs' in pack:
        raise ValueError('Use RGB-only fold 5')
    times = fp.frame_times(pack)
    labels, masks = {}, {}
    strata = motion.Strata(pack, ids, labels, masks)
    hist = np.zeros((5, len(METHODS), 18, 18), np.int64)
    counts = defaultdict(lambda: np.zeros(len(METHODS)+1, np.int64))
    saved = []
    model.camera_transform = lambda q: saved.append(q) or q
    seen = 0
    for j, i in enumerate(ids):
        if not j or scenes[j] != scenes[j-1]:
            start, old, prev = j, None, None
            labels.clear()
            masks.clear()
            strata.cache.clear()
            print(seed, scenes[j], seen, round(time.monotonic()-start_time, 1), flush=True)
        if j not in anchors and j+1 not in anchors:
            continue
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        feat = bench.frame_features(pack, i, 'cpu', model.variant)
        y, _, _, _ = model.forward_frame(feat, None, pts, None, None)
        now = y[0].softmax(-1).half().contiguous()
        del y
        prior = project_prior(saved.pop(), pack['s2e'][i], pack['K'][i])
        if j not in anchors:
            old, prev = now, prior
            continue
        obs = (old if old is not None else torch.zeros_like(now), now)
        delta = np.eye(4) if j == start else pack['prev2cur'][i].numpy()
        if j-start >= 2:
            recent = ids[j-2:j+1]
            delta = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                               np.diff([times[v] for v in recent]), meta['ego'])
        table0 = fp.indices(delta, 0, 200, 200, 'cpu')
        r = contrast(prior, prev, table0[:, 2])
        for k in range(5):
            t = ids[j+k]
            if t not in labels:
                with np.load(pack['gt_paths'][t], allow_pickle=False) as data:
                    labels[t] = torch.from_numpy(data['semantics'])
                    masks[t] = torch.from_numpy(data['mask_camera'].astype(bool))
            gt = labels[t].numpy().ravel()
            keep = masks[t].numpy().ravel() & (gt < 18)
            # One site uniformly in every 64 contiguous voxels. Same sample
            # for all heads and both seeds. The dense strata have no extra
            # weight in the sampled confusion matrix.
            uniform = np.arange(0, len(gt), 64) + np.random.default_rng(t).integers(64, size=len(gt)//64)
            uniform = uniform[keep[uniform]]
            regions = list(strata.subsets(i, t))
            selected = np.unique(np.concatenate([uniform] + [row[-1] for row in regions]))
            table = table0 if k == 0 else fp.indices(delta, k, 200, 200, 'cpu')
            pred = predict(heads, obs, table, torch.as_tensor(selected), k, r).numpy()
            sub = pred[:, np.searchsorted(selected, uniform)]
            ref = gt[uniform].astype(np.int32)*18
            for m, values in enumerate(sub):
                hist[k,m] += np.bincount(ref + values, minlength=324).reshape(18,18)
            for _, cls, status, region, sites in regions:
                key = f'{k}/{cls}/{status}/{region}'
                hits = (pred[:, np.searchsorted(selected, sites)] == cls).sum(1)
                for scope in ('all', scenes[j]):
                    row = counts[scope + '/' + key]
                    row[0] += len(sites)
                    row[1:] += hits
        old, prev = now, prior
        del labels[i], masks[i]
        strata.cache.pop(i, None)
        seen += 1
    sampled = {str(k): {m: metric(h) for m, h in zip(METHODS, cm)}
               for k, cm in enumerate(hist)}
    sampled['pooled_future'] = {m: metric(h) for m, h in zip(METHODS, hist[1:].sum(0))}
    sampled['mean_future'] = {
        m: {key: sum(sampled[str(k)][m][key] for k in range(1, 5))/4
            for key in sampled['0'][m]} for m in METHODS}
    return dict(seed=seed, sha256=meta['sha256'], scenes=meta['train_scenes'], anchors=seen,
                evaluation='in-sample fold 5 train, frozen RGB features and frozen v100_repair weights',
                sampled_1_in_64=sampled, dense_region_columns=['voxels', *METHODS],
                region_key='scene/step/class/status/region, counts predicted as class (vacated = ghost)',
                dense_regions={key: row.tolist() for key, row in sorted(counts.items())},
                seconds=time.monotonic()-start_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=(0, 1))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or Path(f'experiment_reports/v102_probe_{args.seed}.json')
    if out.exists():
        parser.error('Report already exists. Use --out with a fresh path.')
    report = run(args.seed)
    with out.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['sampled_1_in_64']['mean_future'])
