"""Subrow position error tolerance curve with frozen clipped readout weights.

Holds coarse semantic/depth inputs, camera calibration, 3D lifting coordinates,
and the fitted clipped readout weights strictly identical across perturbations.
Reports mixed-cell ordering concordance alongside 3D metrics, strip edits,
VRU error decomposition, and range/occlusion stratification.
"""
import argparse
import csv
from itertools import permutations
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


thin = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_thin_structure.py'))))
c, s, probe, rows = thin.c, thin.s, thin.probe, thin.rows
CASES = thin.CASES
EDITS = thin.EDITS
TRAIN = range(391000, 391048)
TEST = range(392000, 392064)
ROAD, WALK, MOTO, PED, FREE = 11, 13, 6, 7, 17

NON_ID_PERMS = torch.tensor([p for p in permutations(range(4)) if p != (0, 1, 2, 3)],
                            dtype=torch.long)
ADJ_SWAPS = torch.tensor([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], dtype=torch.long)

PERTURBATIONS = (
    'clean',
    'adj_10', 'adj_25', 'adj_50', 'adj_75', 'adj_100',
    'shift_025', 'shift_050', 'shift_100',
    'perm_10', 'perm_25', 'perm_50', 'perm_75', 'perm_100',
    'drop_25', 'drop_50', 'drop_75',
    'flat',
)
ALL_MODES = ('sharp', *PERTURBATIONS)


def perturb_subrows(observed, kind, seed):
    """Perturb [V, 4, H, W] subrow offsets deterministically per scene."""
    if kind == 'clean':
        return observed.clone()
    if kind == 'flat':
        return torch.zeros_like(observed)
    gen = torch.Generator().manual_seed(seed + 712931)
    v, r, h, w = observed.shape
    assert r == 4
    out = observed.clone()
    if kind.startswith('adj_'):
        prob = int(kind.split('_')[1]) / 100.
        mask = torch.rand(v, h, w, generator=gen) < prob
        choice = torch.randint(0, 3, (v, h, w), generator=gen)
        perm = ADJ_SWAPS[choice].permute(0, 3, 1, 2)
        swapped = observed.gather(1, perm)
        out = torch.where(mask[:, None], swapped, out)
    elif kind.startswith('perm_'):
        prob = int(kind.split('_')[1]) / 100.
        mask = torch.rand(v, h, w, generator=gen) < prob
        choice = torch.randint(0, len(NON_ID_PERMS), (v, h, w), generator=gen)
        perm = NON_ID_PERMS[choice].permute(0, 3, 1, 2)
        permuted = observed.gather(1, perm)
        out = torch.where(mask[:, None], permuted, out)
    elif kind.startswith('drop_'):
        prob = int(kind.split('_')[1]) / 100.
        mask = torch.rand(v, h, w, generator=gen) < prob
        out = torch.where(mask[:, None], torch.zeros_like(out), out)
    elif kind.startswith('shift_'):
        delta = int(kind.split('_')[1]) / 100.
        signs = (torch.randint(0, 2, (v, 1, h, w), generator=gen).float() * 2. - 1.)
        pos = (torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1) + signs * delta).clamp(0., 3.)
        lo = pos.floor().long().clamp(0, 3)
        hi = (lo + 1).clamp(0, 3)
        frac = pos - lo.float()
        shifted = observed.gather(1, lo).lerp(observed.gather(1, hi), frac)
        out = shifted - shifted.mean(1, keepdim=True)
    else:
        raise ValueError(f'Unknown perturbation: {kind}')
    return out


def subrow_ordering_stats(clean, perturbed):
    """Mixed-cell pairwise concordance and argmax-row match across all views."""
    # clean, perturbed: [V, 4, H, W]
    spread = clean.amax(1) - clean.amin(1)
    mixed = spread > 1e-4
    n_mixed = int(mixed.sum())
    if n_mixed == 0:
        return np.zeros(4, dtype=np.float64)
    c = clean.permute(0, 2, 3, 1)[mixed]     # [M, 4]
    p = perturbed.permute(0, 2, 3, 1)[mixed] # [M, 4]
    # All 6 unordered pairs (i < j)
    dc = torch.stack([c[:, i] - c[:, j] for i in range(4) for j in range(i + 1, 4)], 1)
    dp = torch.stack([p[:, i] - p[:, j] for i in range(4) for j in range(i + 1, 4)], 1)
    active = dc.abs() > 1e-6
    agree = (dc * dp > 0).float() + 0.5 * (dp.abs() <= 1e-6).float()
    pair_sum = float((agree * active).sum())
    pair_den = float(active.sum())
    # Argmax-row match (unique argmax in clean)
    top2 = c.topk(2, dim=1)
    uniq = (top2.values[:, 0] - top2.values[:, 1]) > 1e-6
    n_uniq = int(uniq.sum())
    if n_uniq > 0:
        pu = p[uniq]
        p_top2 = pu.topk(2, dim=1)
        exact_hit = (p_top2.indices[:, 0] == top2.indices[uniq, 0]) & (
            (p_top2.values[:, 0] - p_top2.values[:, 1]) > 1e-6)
        arg_hit = float(exact_hit.sum())
    else:
        arg_hit = 0.
    return np.array([pair_sum, pair_den, arg_hit, float(n_uniq)], dtype=np.float64)


def blocked_boxes(x, y, boxes):
    """Analytic ray-box occlusion from camera origin (0, 0, 1.6) to ground z=0."""
    occluded = torch.zeros_like(x, dtype=torch.bool)
    for _, width, height, length, front, centre in boxes:
        start = (front / y.clamp_min(1e-6)).clamp_min(max(0., 1. - height / 1.6))
        stop = ((front + length) / y.clamp_min(1e-6)).clamp_max(1.)
        left, right = x * start, x * stop
        occluded |= ((start < stop) & (torch.minimum(left, right) < centre + width / 2)
                     & (torch.maximum(left, right) > centre - width / 2))
    return occluded


def voxel_strata(data, ids):
    """Per-voxel range band (0=near,1=mid,2=far) and ground occlusion flag."""
    cols = data.col
    stride = (s.NX + 2) * (s.NY + 2)
    scene_idx = cols // stride
    rem = cols % stride
    ix = rem // (s.NY + 2) - 1
    iy = rem % (s.NY + 2) - 1
    iz = data.target[:, 0]
    band = (iy >= 50).long() + (iy >= 75).long()  # <20m, 20-30m, >=30m
    # Ground occlusion (z==0 => iz==2 since z = 0.4*(iz-2))
    occ = torch.zeros_like(band)
    for j, seed in enumerate(ids):
        rng = torch.Generator().manual_seed(843105 + seed)
        offset = .4 * torch.rand(2, generator=rng) - .2
        m = (scene_idx == j) & (iz == 2)
        if m.any():
            x = .4 * (ix[m].float() + .5) - 28. - offset[0]
            y = .4 * (iy[m].float() + .5) - offset[1]
            occ[m] = blocked_boxes(x, y, s.sim.objects(seed)).long()
    return scene_idx, band, occ, (iz == 2)


def cache_case(ids, case):
    """Prepare base 3D data and per-scene raw camera inputs once per layout."""
    layout = thin.layout_for(case)
    raw = []

    def split(seed, depth, semantic):
        d, q, labels = rows.measurements(seed, depth, semantic, layout)
        geom, poses, grid = rows.stress.calibration(seed, probe.p.speed(seed))
        pair = q[:, 11:14:2]
        obs = rows.observed(labels)
        raw.append((seed, pair, d, obs, geom, poses, grid))
        return c.a.r.directional_split(depth, semantic)

    def project(*args):
        return c.a.lift(*args, 'tri')

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split, lift_override=project)
    return data, raw


def build_maps(raw, kind):
    maps = []
    order_stats = []
    for seed, pair, d, obs, geom, poses, grid in raw:
        if kind == 'sharp':
            detail = torch.zeros_like(obs)
            mode = 'sharp'
        else:
            detail = perturb_subrows(obs, kind, seed)
            mode = 'clipped'
            order_stats.append(subrow_ordering_stats(obs, detail))
        cameras = list(zip(pair.split(1), d.split(1), detail.split(1)))
        maps.append(probe.lift.ground_maps(cameras, geom, poses, (256, 704), grid,
                                           (s.NY, s.NX), mode))
    stats = np.stack(order_stats) if order_stats else None
    return torch.cat(maps), stats


@torch.no_grad()
def eval_mode(nets, item, count, case, anchor, strata):
    truth = item.target[:, 1]
    scene_idx, band, occ, is_ground = strata
    pred = torch.stack([torch.cat([net(item, idx).argmax(1)
                                   for idx in torch.arange(len(truth)).split(16384)]) for net in nets])
    hist = np.stack([probe.g.histograms(item, y, count) for y in pred])
    # Range-stratified histograms: [3 seeds, count, 3 bands, 18, 18]
    pairs = truth * 18 + pred  # [3, N]
    band_hist = []
    for y in pairs:
        keys = (scene_idx * 3 + band) * 324 + y
        band_hist.append(torch.bincount(keys, minlength=count * 3 * 324).view(count, 3, 18, 18).numpy())
    band_hist = np.stack(band_hist)
    # Ground occlusion-stratified histograms: [3, count, 2 (vis/occ), 18, 18]
    occ_hist = []
    g_mask = is_ground
    for y in pairs:
        keys = (scene_idx[g_mask] * 2 + occ[g_mask]) * 324 + y[g_mask]
        occ_hist.append(torch.bincount(keys, minlength=count * 2 * 324).view(count, 2, 18, 18).numpy())
    occ_hist = np.stack(occ_hist)
    out = {case: hist, case + '_band': band_hist, case + '_occ': occ_hist}
    if case == 'bend':
        anchor.update(truth=truth, pred=pred, col=item.col, z=item.target[:, 0])
    if case in EDITS:
        if not (torch.equal(anchor['col'], item.col) and torch.equal(anchor['z'], item.target[:, 0])):
            raise ValueError('Edit must preserve ordered voxels')
        masks = thin.edit_masks(anchor['truth'], truth, anchor['pred'], pred, case == 'reverse')
        for label, (valid, ok) in masks.items():
            prefix = f'{case}_{label}'
            out[prefix + '_total'] = torch.bincount(scene_idx[valid], minlength=count).numpy()
            out[prefix + '_paired'] = np.stack([torch.bincount(scene_idx[valid & hit], minlength=count)
                                                for hit in ok])
            # Also stratify strip edits by range band and occlusion
            for b_id, b_name in enumerate(('near', 'mid', 'far')):
                bv = valid & (band == b_id)
                out[f'{prefix}_{b_name}_total'] = torch.bincount(scene_idx[bv], minlength=count).numpy()
                out[f'{prefix}_{b_name}_paired'] = np.stack([
                    torch.bincount(scene_idx[bv & hit], minlength=count) for hit in ok])
            for o_id, o_name in enumerate(('vis', 'occ')):
                ov = valid & (occ == o_id)
                out[f'{prefix}_{o_name}_total'] = torch.bincount(scene_idx[ov], minlength=count).numpy()
                out[f'{prefix}_{o_name}_paired'] = np.stack([
                    torch.bincount(scene_idx[ov & hit], minlength=count) for hit in ok])
    return out


def run(folder):
    data, raw = cache_case(TRAIN, 'train')
    models = {}
    for name in ('sharp', 'clipped'):
        maps, _ = build_maps(raw, 'sharp' if name == 'sharp' else 'clean')
        models[name] = probe.g.road.fit(probe.feature(data, {name: maps}, name))
        print('Fitted', name, flush=True)
    del data, raw
    results = {m: dict(train=np.array(TRAIN), test=np.array(TEST)) for m in ALL_MODES}
    anchors = {m: {} for m in ALL_MODES}
    for case in CASES:
        data, raw = cache_case(TEST, case)
        strata = voxel_strata(data, TEST)
        for mode in ALL_MODES:
            maps, ostats = build_maps(raw, mode)
            nets = models['sharp'] if mode == 'sharp' else models['clipped']
            item = probe.feature(data, {mode: maps}, mode)
            res = eval_mode(nets, item, len(TEST), case, anchors[mode], strata)
            results[mode].update(res)
            if ostats is not None:
                results[mode][case + '_order'] = ostats
            metrics = s.metrics(res[case].sum(1))
            extra = ''
            if case in EDITS:
                def ratio(k):
                    return 100 * res[f'{case}_{k}_paired'].sum(1).mean() / max(res[f'{case}_{k}_total'].sum(), 1)
                extra = f' both={ratio("both_correct"):.2f} spill={ratio("spill"):.2f}'
            conc = ''
            if ostats is not None:
                ps = ostats.sum(0)
                conc = f' pair_conc={100*ps[0]/max(ps[1],1):.1f} arg={100*ps[2]/max(ps[3],1):.1f}'
            if case in ('bend', 'junction', 'transverse', 'narrow', 'reverse'):
                print(mode, case, f'miou={metrics["miou"].mean():.3f}',
                      f'road={metrics["road"].mean():.2f}', f'walk={metrics["sidewalk"].mean():.2f}',
                      f'moto={metrics["motorcycle"].mean():.2f}', f'ped={metrics["pedestrian"].mean():.2f}',
                      extra, conc, flush=True)
            del item, maps
        del data, raw
    for mode, out in results.items():
        np.savez_compressed(folder / f'tol_{mode}.npz', **out)


def bootstrap_rate(a, b, field, draws=2048):
    totals = a[field + '_total']
    if not np.array_equal(totals, b[field + '_total']):
        raise ValueError(f'Mismatched totals for {field}')
    if not totals.sum():
        return None
    return c.suite.paired_change(a, b, field)


def extra_vru_stats(h):
    """Per-seed missed_empty and wrong_class counts for motorcycle and pedestrian."""
    out = {}
    for name, cls in (('moto', MOTO), ('ped', PED)):
        out[f'{name}_miss'] = h[..., cls, FREE]
        other = h[..., cls, :FREE].sum(-1) - h[..., cls, cls]
        out[f'{name}_wrong'] = other
    return out


def summarize(folder, main_csv, strat_csv):
    results = {}
    for mode in ALL_MODES:
        with np.load(folder / f'tol_{mode}.npz', allow_pickle=False) as src:
            if not np.array_equal(TEST, src['test']):
                raise ValueError('Unmatched test IDs')
            results[mode] = dict(src)

    with main_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'mode', 'pair_concordance', 'argmax_match',
                    'metric', 'before', 'after', 'delta', 'low95', 'high95',
                    'seed0', 'seed1', 'seed2', 'sites'])
        for case in CASES:
            for ref in ('sharp', 'clean'):
                for mode in PERTURBATIONS:
                    if ref == mode:
                        continue
                    a, b = results[ref], results[mode]
                    ostats = b[case + '_order'].sum(0)
                    pconc = 100. * ostats[0] / max(ostats[1], 1.)
                    amatch = 100. * ostats[2] / max(ostats[3], 1.)
                    stats = s.paired_metrics(a[case], b[case])
                    counts = {}
                    if case in EDITS:
                        for label in ('both_correct', 'spill'):
                            field = f'{case}_{label}'
                            val = bootstrap_rate(a, b, field)
                            if val is not None:
                                stats[label] = val
                                counts[label] = int(a[field + '_total'].sum())
                    # Add VRU missed/wrong counts (mean over seeds)
                    va, vb = extra_vru_stats(a[case].sum(1)), extra_vru_stats(b[case].sum(1))
                    for k in va:
                        diff = vb[k] - va[k]
                        w.writerow([case, ref, mode, f'{pconc:.4f}', f'{amatch:.4f}', k,
                                    f'{va[k].mean():.2f}', f'{vb[k].mean():.2f}', f'{diff.mean():.2f}',
                                    '', '', *[f'{v:.2f}' for v in diff], ''])
                    for metric, val in stats.items():
                        if val['interval'] is None:
                            continue
                        scores = [val['before'], val['after'], val['delta'], *val['interval'], *val['seeds']]
                        w.writerow([case, ref, mode, f'{pconc:.4f}', f'{amatch:.4f}', metric,
                                    *[f'{v:.5f}' for v in scores], counts.get(metric, '')])

    with strat_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'stratum', 'mode', 'metric', 'before_sharp', 'after', 'delta',
                    'low95', 'high95', 'sites'])
        for case in CASES:
            a = results['sharp']
            for mode in ('clean', 'adj_10', 'adj_25', 'adj_50', 'adj_100',
                         'shift_025', 'shift_050', 'shift_100',
                         'perm_10', 'perm_25', 'perm_50', 'perm_100',
                         'drop_50', 'flat'):
                b = results[mode]
                # Range bands
                for b_id, b_name in enumerate(('near', 'mid', 'far')):
                    st = s.paired_metrics(a[case + '_band'][:, :, b_id], b[case + '_band'][:, :, b_id])
                    for metric in ('miou', 'geometry', 'road', 'sidewalk', 'motorcycle', 'pedestrian'):
                        val = st[metric]
                        if val['interval'] is None:
                            continue
                        w.writerow([case, f'range_{b_name}', mode, metric,
                                    f'{val["before"]:.5f}', f'{val["after"]:.5f}', f'{val["delta"]:.5f}',
                                    f'{val["interval"][0]:.5f}', f'{val["interval"][1]:.5f}', ''])
                    if case in EDITS:
                        for label in ('both_correct', 'spill'):
                            field = f'{case}_{label}_{b_name}'
                            val = bootstrap_rate(a, b, field)
                            if val is not None:
                                w.writerow([case, f'range_{b_name}', mode, label,
                                            f'{val["before"]:.5f}', f'{val["after"]:.5f}', f'{val["delta"]:.5f}',
                                            f'{val["interval"][0]:.5f}', f'{val["interval"][1]:.5f}',
                                            int(a[field + '_total'].sum())])
                # Ground visibility/occlusion
                for o_id, o_name in enumerate(('vis', 'occ')):
                    st = s.paired_metrics(a[case + '_occ'][:, :, o_id], b[case + '_occ'][:, :, o_id])
                    for metric in ('road', 'sidewalk'):
                        val = st[metric]
                        if val['interval'] is None:
                            continue
                        w.writerow([case, f'ground_{o_name}', mode, metric,
                                    f'{val["before"]:.5f}', f'{val["after"]:.5f}', f'{val["delta"]:.5f}',
                                    f'{val["interval"][0]:.5f}', f'{val["interval"][1]:.5f}', ''])
                    if case in EDITS:
                        for label in ('both_correct', 'spill'):
                            field = f'{case}_{label}_{o_name}'
                            val = bootstrap_rate(a, b, field)
                            if val is not None:
                                w.writerow([case, f'ground_{o_name}', mode, label,
                                            f'{val["before"]:.5f}', f'{val["after"]:.5f}', f'{val["delta"]:.5f}',
                                            f'{val["interval"][0]:.5f}', f'{val["interval"][1]:.5f}',
                                            int(a[field + '_total'].sum())])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--summary', type=Path)
    ap.add_argument('--stratified', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        strat = args.stratified or args.summary.with_name(args.summary.stem + '_stratified.csv')
        summarize(args.folder, args.summary, strat)
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        run(args.folder)
