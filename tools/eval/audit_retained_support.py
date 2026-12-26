"""Fold-5 RGB-only support audit before voxelization. No training or fitting.

Each visible quadrant first-hit is one trial. d0 means exact depth, d1 also
accepts one adjacent bin. c0/c1 additionally require a matching argmax P(c|d)
in the selected bin. All methods keep the original per-ray K before clipping.

Only score_oracle uses GT to bound the number of possible exact hits. Within
each reported group, it can independently spend K on the best distinct depths
for that group. These upper bounds are not simultaneous or deployable.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_predicted_landing as landing
from tools.eval.forecast_priorocc_mini import DYNAMIC

b = landing.b
MODELS = {'Real_v96_both': 'v96_geometry', 'Real_v101_assign': 'v101_geometry'}
GROUPS = {
    'original': MODELS,
    'v103': dict.fromkeys(('Real_v90_early', *b.V9_TEACHER),'v103_geometry'),
    'v105': dict.fromkeys(b.FIRST_STUDENTS,'v105_geometry'),
    'v106': dict.fromkeys(b.CITY_STUDENTS,'v106_geometry'),
}
METHODS = ('live', 'class_mass', 'cover')
METRICS = ('d0', 'd1', 'c0', 'c1')


def cover(dp, budget):
    """Maximize predicted depth mass within one bin of K selected centers.

    With nonnegative masses and 3K<D, overlapping windows can be separated
    without losing coverage. Solve weighted interval selection by prefix
    maxima. For 3K>=D cover everything and fill spare slots by probability.
    """
    n, depth = dp.shape
    if depth < 3 or not ((budget >= 1) & (budget <= depth)).all():
        raise ValueError('Invalid per-ray depth budget')
    result = torch.zeros_like(dp, dtype=torch.bool)
    full = budget*3 >= depth
    if full.any():
        mask = result[full]
        mask[:, 1::3] = True
        if depth % 3 == 1:
            mask[:, -1] = True
        order = dp[full].masked_fill(mask, -1).argsort(1, descending=True)
        extra = budget[full] - mask.sum(1)
        pad = torch.arange(depth)[None, :] < extra[:, None]
        result[full] = mask | torch.zeros_like(mask).scatter_(1, order, pad)
    if full.all():
        return result
    k = budget.masked_fill(full, 0)
    windows = dp[:, :-2] + dp[:, 1:-1] + dp[:, 2:]
    choices = []
    # At stage i the leftmost possible window starts at column 3*i.
    for i in range(int(k.max())):
        scores = windows[:, 3*i:]
        if i:
            scores = scores + best[:, :-3]
        best, starts = scores.cummax(1)
        choices.append(starts.to(torch.uint8))
    cursor = torch.zeros(n, dtype=torch.long)
    for i in reversed(range(len(choices))):
        active = torch.where(k > i)[0]
        cursor[k == i+1] = choices[i].size(1)-1
        cursor[active] = choices[i][active, cursor[active]].long()
        result[active, cursor[active]+3*i+1] = True
    return result


def selection(dp, confidence):
    live = dp > 1./dp.size(1)
    live.scatter_(1, dp.argmax(1, keepdim=True), True)
    budget = live.sum(1)
    # For exact joint MAP hits, spend the same K on p(d)*max_c p(c|d).
    order = (dp*confidence).argsort(1, descending=True)
    ranked = torch.arange(dp.size(1))[None, :] < budget[:, None]
    semantic = torch.zeros_like(live).scatter_(1, order, ranked)
    expanded = cover(dp, budget)
    if not torch.equal(expanded.sum(1), budget) or not torch.equal(semantic.sum(1), budget):
        raise ValueError('Ray budget changed')
    return torch.stack((live, semantic, expanded))


def predict(net, feat):
    """Evaluate the same joint energy as compute_live_joint_q, before pruning."""
    top = feat[0] if isinstance(feat, tuple) else feat
    raw = net.depth_conv(top.float())
    dp, anchor, _, u, v = net.lifter.forward_marginal(raw[:, :b.D_BINS], raw[:, b.D_BINS:])
    if net.variant == 'Real_v101_assign':
        logits, owner = net.subcell(*feat[1:])
        anchor = b.pv7.prior_anchor(anchor, logits.float().softmax(2).mean(1), learned=True)
        du, dv = b.subcell.factors(logits, owner)
        u, v = torch.cat((u, du), 1), torch.cat((v, dv), 1)
    n, d, h, w = dp.shape
    u = u.reshape(n,d,h,w,-1).permute(0,2,3,1,4).reshape(-1,d,v.size(1))
    a = anchor.permute(0,2,3,1).reshape(-1,1,v.size(2))
    energy = torch.bmm(u,v).mul_(net.lifter.j_scale.float()).add_(a)
    confidence, cls = energy.softmax(2).max(2)
    dp = dp.permute(0,2,3,1).reshape(-1,d)
    masks = selection(dp, confidence)
    return masks.numpy(), cls.numpy()


def score_oracle(ray, depth, budget, eligible, bins):
    """Exact count bound with fixed RGB top classes or with no class constraint."""
    r, d = ray[eligible], depth[eligible]
    # At most four hits. Only rays with fewer slots than hits need sorting.
    count = np.bincount(r, minlength=len(budget))
    short = count > budget
    if not short.any():
        return len(r)
    use = short[r]
    compact = np.cumsum(short)-1
    freq = np.bincount(compact[r[use]]*bins+d[use], minlength=short.sum()*bins)
    ordered = np.sort(freq.reshape(-1, bins), axis=1)[:, ::-1]
    return len(r) - int(use.sum()) + int((ordered*(np.arange(bins) < budget[short,None])).sum())


def support(pred, ray, depth, cls):
    masks, top = pred
    neighbors = (depth[:, None]+np.arange(-1,2)).clip(0, top.shape[1]-1)
    chosen = masks[:, ray[:,None], neighbors]
    right = top[ray[:,None], neighbors] == cls[:,None]
    semantic = chosen & right
    raw = np.stack((chosen[:,:,1], chosen.any(2), semantic[:,:,1], semantic.any(2)), 2)
    return raw, right


def rows(pred, target, grid_valid):
    (cam, d, y, x), _, _, _, exact, c, mixed, paired = target
    ray = ((cam*b.FH+y)*b.FW+x).numpy()
    d, c, exact, mixed, paired = [z.numpy() for z in (d, c, exact, mixed, paired)]
    masks, top = pred
    live = masks[0]
    budget = live.sum(1)
    metrics, right = support(pred, ray, d, c)
    active = np.bincount(ray, minlength=len(budget)) > 0
    occupied = (live & grid_valid).sum(1)
    adjacent = (live[:, :-1] & live[:, 1:]).sum(1)
    # Match the project's range convention, XY distance of the hit voxel.
    radius = .4*np.hypot(exact//(200*16)+.5-100, exact//16%200+.5-100)
    dynamic = np.isin(c, DYNAMIC)
    groups = dict(all=c>=0, mixed=mixed, paired=paired, single_class=~mixed,
                  dynamic8=dynamic, static9=~dynamic, car=c==4, pedestrian=c==7,
                  bicycle=c==2, motorcycle=c==6, truck=c==10, road=c==11,
                  mixed_dynamic8=mixed & dynamic, mixed_car=mixed & (c==4),
                  mixed_pedestrian=mixed & (c==7))
    for tag, span in [('near', radius<20), ('middle', (radius>=20)&(radius<40)), ('far', radius>=40)]:
        groups[tag] = span
        for kind in ('dynamic8', 'car', 'pedestrian', 'mixed'):
            groups[tag+'_'+kind] = span & groups[kind]
    for key, keep in groups.items():
        take = np.unique(ray[keep])
        if key == 'all':
            # Retain the hit-only ray denominator. All camera rays are separate.
            take = np.flatnonzero(active)
        seen = int(keep.sum())
        vals = dict(hits=seen, oracle_d0=score_oracle(ray,d,budget,keep,top.shape[1]),
                    oracle_c0=score_oracle(ray,d,budget,keep & right[:,1],top.shape[1]),
                    all_bins_c0=int(right[keep,1].sum()), all_bins_c1=int(right[keep].any(1).sum()))
        for method, scores in zip(METHODS, metrics[:, keep].sum(axis=1)):
            vals.update({method+'_'+m: int(k) for m,k in zip(METRICS,scores)})
        # Avoid conflating many nearby quadrant hits with many unique voxels.
        _, ids, frequency = np.unique(exact[keep], return_inverse=True, return_counts=True)
        vals['xyz'] = len(frequency)
        for m, score in zip(METRICS, metrics[0, keep].T):
            hits = np.bincount(ids, weights=score, minlength=len(frequency))
            vals['xyz_any_'+m] = int((hits > 0).sum())
            vals['xyz_equal_'+m] = float((hits/frequency).sum())
        yield key, vals, np.bincount(budget[take], minlength=top.shape[1]+1), occupied[take].sum(), adjacent[take].sum()
    for key, take in [('rays_all', np.ones_like(active)), ('rays_no_hit', ~active)]:
        yield key, {}, np.bincount(budget[take], minlength=top.shape[1]+1), occupied[take].sum(), adjacent[take].sum()


def summarize(totals):
    for (model, seed, scene, group), values in sorted(totals.items()):
        hist = values.pop('hist')
        n = hist.sum()
        bins = hist @ np.arange(len(hist))
        pct = lambda i: int(np.searchsorted(hist.cumsum(), n*i)) if n else ''
        inside, adjacent = values.pop('grid'), values.pop('adjacent')
        row = dict(model=model, seed=seed, scene=scene, group=group, rays=n,
                   mean_k=bins/n if n else '', k10=pct(.1), k50=pct(.5), k90=pct(.9),
                   mean_in_grid=inside/n if n else '',
                   adjacent_fraction=adjacent/bins if bins else '')
        row.update(hits=values.get('hits', ''), xyz=values.get('xyz', ''))
        for key, number in values.items():
            if key in ('hits', 'xyz'):
                continue
            denom = values['xyz'] if key.startswith('xyz_') else values['hits']
            row[key+'_pct'] = 100*number/denom if denom else ''
        yield row


@torch.inference_mode()
def run(out, group='original'):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    models = GROUPS[group]
    scales = landing.VARIANT in models
    pack = b.input_cache('work_dirs/v101_rgb.json' if scales else 'work_dirs/v86_rgb.pt', mmap=True)
    if set(pack) & {'segs', 'layout', 'subcell_labels'}:
        raise ValueError('Only RGB features are permitted')
    _, val = b.scene_split(pack['scenes'], 5)
    if len(val)!=162:
        raise ValueError('Expected fold 5')
    nets = {}
    for name, folder in models.items():
        for seed in (0,1):
            path = Path('work_dirs') / folder / f'{name}_{seed}.pth'
            b.verify_fold(path, 5)
            net = b.RealV7BenchModel(name, pack['depth_w'], pack['depth_b']).eval()
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            if net.requires_prior:
                raise ValueError('External prior not allowed')
            nets[name, seed] = net
    totals = defaultdict(lambda: defaultdict(int))
    for j, i in enumerate(val):
        scene = pack['scenes'][i]
        if j%20 == 0:
            print(j, scene, flush=True)
        features = b.frame_features(pack, i, 'cpu', landing.VARIANT if scales else 'Real_v96_both')
        predictions = {key: predict(net, features if not scales or key[0] == landing.VARIANT else features[0])
                       for key, net in nets.items()}
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(pack['gt_paths'][i], allow_pickle=False) as data:
            labels = torch.from_numpy(data['semantics'])
            mask = torch.from_numpy(data['mask_camera'].astype(bool))
        target = landing.targets(points, labels, mask, b.GRID_CFG)
        valid = (landing.voxel(points, b.GRID_CFG, labels.shape) >= 0)
        valid = valid.permute(0,2,3,1).reshape(-1, b.D_BINS).numpy()
        for (name, seed), pred in predictions.items():
            for group, stats, hist, grid, adj in rows(pred, target, valid):
                for scope in (scene, 'all'):
                    item = totals[name, seed, scope, group]
                    for k, v in stats.items():
                        item[k] += v
                    item['hist'] += hist
                    item['grid'] += grid
                    item['adjacent'] += adj
    results = list(summarize(totals))
    with out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('Wrote', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--group', choices=tuple(GROUPS), default='original')
    args = parser.parse_args()
    filename = 'v105_support' if args.group=='original' else args.group+'_trained_support'
    run(args.out or Path('experiment_reports')/(filename+'.csv'), args.group)
