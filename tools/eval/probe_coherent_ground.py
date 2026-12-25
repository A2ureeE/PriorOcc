"""Validate Innovation A: Bregman marginal conservation, Empirical-Bayes multi-view
coherence shrinkage, and decoupled ground-detail residual.

Part 1 (--mode tolerance):
  Tests on the Phase 1 split (391000/392000) across clean, adjacent swaps,
  continuous shifts, permutations, flat, and the coarse-only student predictor.
Part 2 (--mode holdout):
  Fresh independent retraining split (393000/394000), 3 seeds, all 7 layouts.
  Reports 9-class mIoU, geometry, road, sidewalk, motorcycle, pedestrian,
  paired strip accuracy, forward/reverse spill, and 2048-draw paired 95% CIs.
"""
import argparse
import copy
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


tol = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_subrow_tolerance.py'))))
thin, c, s, probe, rows = tol.thin, tol.c, tol.s, tol.probe, tol.rows
student = thin.student
CASES, EDITS = thin.CASES, thin.EDITS
MOTO, PED, ROAD, WALK, FREE = 6, 7, 11, 13, 17
HOLDOUT_TRAIN = range(393000, 393048)
HOLDOUT_TEST = range(394000, 394064)


class DecoupledReadout(nn.Module):
    """Shared trunk reads ONLY smooth sharp ground maps; a class-isolated residual
    head injects 2-channel ground detail solely into logits [11, 13].

    Zero-initialized residual head preserves sharp_full identically at init and
    prevents ground-detail gradients from hijacking trunk capacity from VRUs.
    """
    def __init__(self, base_net):
        super().__init__()
        self.base = base_net
        # Reads 3x3 stencil of 2-channel ground residual (road, sidewalk) delta
        self.detail = nn.Linear(2 * 9, s.NZ * 2, bias=False)
        nn.init.zeros_(self.detail.weight)
        self.register_buffer('offsets', self.base.offsets.clone())

    def forward(self, sharp_data, delta_g, rows_idx):
        score = self.base(sharp_data, rows_idx)
        loc = sharp_data.col[rows_idx]
        unique, inverse = loc.unique(return_inverse=True)
        patch = delta_g[unique[:, None] + self.offsets]  # [U, 9, 2]
        d_rw = self.detail(patch.flatten(1)).view(-1, s.NZ, 2)[inverse, sharp_data.target[rows_idx, 0]]
        out = score.clone()
        out[:, ROAD] = score[:, ROAD] + d_rw[:, 0]
        out[:, WALK] = score[:, WALK] + d_rw[:, 1]
        return out


def make_delta_g(sharp_item, target_item):
    """Extract the 2-channel ground residual (plus/minus average) relative to sharp."""
    s_rw = sharp_item.features[:, [13, 15, 30, 32]].view(-1, 2, 2).mean(1)
    t_rw = target_item.features[:, [13, 15, 30, 32]].view(-1, 2, 2).mean(1)
    return t_rw - s_rw


def fit_decoupled(sharp_data, target_data, seed, steps=1000, *, base_net=None, freeze_trunk=True):
    """Fit decoupled residual readout strictly confound-free.

    If freeze_trunk=True, deep-copies `base_net`, freezes ALL base parameters,
    asserts none require grad before training, and asserts exact bitwise equality
    of base weights after training.
    """
    if freeze_trunk:
        if base_net is None:
            raise ValueError('Must pass pre-fitted sharp_nets[seed] when freeze_trunk=True')
        base = copy.deepcopy(base_net)
        for p in base.parameters():
            p.requires_grad_(False)
        before_w0 = base.layers[0].weight.detach().clone()
    else:
        torch.manual_seed(seed)
        base = s.Readout(height=False, width=36, grouped=True)
    net = DecoupledReadout(base)
    if freeze_trunk:
        assert all(not p.requires_grad for p in net.base.parameters()), 'Base must stay frozen'
    delta_g = make_delta_g(sharp_data, target_data)
    params = [p for p in net.parameters() if p.requires_grad]
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(sharp_data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = sharp_data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    rng_seed = seed + (5500 if freeze_trunk else 0)
    torch.manual_seed(rng_seed)
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        score = net(sharp_data, delta_g, idxs)
        loss = F.cross_entropy(score, sharp_data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (mu, var) in zip(params, moments):
                mu.lerp_(w.grad, .1)
                var.lerp_(w.grad.square(), .001)
                lr = (.008 if w is net.detail.weight else .004) * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)
    if freeze_trunk:
        assert torch.equal(net.base.layers[0].weight, before_w0), 'Frozen trunk changed!'
    return net.eval()


def cache_with_full_q(ids, case, predict=None):
    """Cache base 3D data, raw camera inputs, and optional student subrow predictions."""
    layout = thin.layout_for(case)
    raw = []
    stu = []

    def split(seed, depth, semantic):
        d, q, labels = rows.measurements(seed, depth, semantic, layout)
        geom, poses, grid = rows.stress.calibration(seed, probe.p.speed(seed))
        pair = q[:, 11:14:2]
        obs = rows.observed(labels)
        raw.append((seed, pair, d, obs, geom, poses, grid))
        if predict is not None:
            stu.append(predict(d, q))
        return c.a.r.directional_split(depth, semantic)

    def project(*args):
        return c.a.lift(*args, 'tri')

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split, lift_override=project)
    return data, raw, stu


def maps_from_raw(raw, gm_mode, detail_kind='clean', stu=None):
    maps = []
    for i, (seed, pair, d, obs, geom, poses, grid) in enumerate(raw):
        if gm_mode == 'sharp':
            detail = torch.zeros_like(obs)
        elif detail_kind == 'student':
            detail = stu[i]
        else:
            detail = tol.perturb_subrows(obs, detail_kind, seed)
        cameras = list(zip(pair.split(1), d.split(1), detail.split(1)))
        maps.append(probe.lift.ground_maps(cameras, geom, poses, (256, 704), grid,
                                           (s.NY, s.NX), gm_mode))
    return torch.cat(maps)


@torch.no_grad()
def eval_std(nets, item, count, case, anchor):
    truth = item.target[:, 1]
    pred = torch.stack([torch.cat([net(item, idx).argmax(1)
                                   for idx in torch.arange(len(truth)).split(16384)]) for net in nets])
    return _pack_eval(item, truth, pred, count, case, anchor)


@torch.no_grad()
def eval_decoupled(nets, sharp_item, target_item, count, case, anchor):
    truth = sharp_item.target[:, 1]
    delta_g = make_delta_g(sharp_item, target_item)
    pred = torch.stack([torch.cat([net(sharp_item, delta_g, idx).argmax(1)
                                   for idx in torch.arange(len(truth)).split(16384)]) for net in nets])
    return _pack_eval(sharp_item, truth, pred, count, case, anchor)


def _pack_eval(item, truth, pred, count, case, anchor):
    res = {case: np.stack([probe.g.histograms(item, y, count) for y in pred])}
    if case == 'bend':
        anchor.update(truth=truth, pred=pred, col=item.col, z=item.target[:, 0])
    if case in EDITS:
        if not (torch.equal(anchor['col'], item.col) and torch.equal(anchor['z'], item.target[:, 0])):
            raise ValueError('Edit must preserve ordered voxels')
        scene = item.col // ((s.NX + 2) * (s.NY + 2))
        masks = thin.edit_masks(anchor['truth'], truth, anchor['pred'], pred, case == 'reverse')
        for label, (valid, ok) in masks.items():
            prefix = f'{case}_{label}'
            res[prefix + '_total'] = torch.bincount(scene[valid], minlength=count).numpy()
            res[prefix + '_paired'] = np.stack([torch.bincount(scene[valid & hit], minlength=count)
                                                for hit in ok])
    return res


def run_tolerance(folder, out_csv):
    train_ids, test_ids = tol.TRAIN, tol.TEST
    predict = student.train_student()
    data, raw, _ = cache_with_full_q(train_ids, 'train', predict=None)
    items = {m: probe.feature(data, {m: maps_from_raw(raw, m)}, m)
             for m in ('sharp', 'clipped', 'bregman', 'coherent')}
    models = {m: probe.g.road.fit(items[m]) for m in ('sharp', 'clipped', 'bregman', 'coherent')}
    models['bregman_decoupled'] = [fit_decoupled(items['sharp'], items['bregman'], seed,
                                                 base_net=models['sharp'][seed], freeze_trunk=True)
                                   for seed in range(3)]
    models['coherent_decoupled'] = [fit_decoupled(items['sharp'], items['coherent'], seed,
                                                  base_net=models['sharp'][seed], freeze_trunk=True)
                                    for seed in range(3)]
    print('Fitted tolerance models (sharp, clipped, bregman, coherent, bregman_decoupled, coherent_decoupled)', flush=True)
    del data, raw, items

    methods = ('sharp', 'clipped', 'bregman', 'coherent', 'bregman_decoupled', 'coherent_decoupled')
    distortions = ('clean', 'adj_25', 'adj_50', 'shift_050', 'perm_25', 'perm_50', 'perm_100', 'student')
    test_cases = ('bend', 'junction', 'transverse', 'reverse')
    rows_out = []
    # Store anchors for bend -> transverse/reverse per (method, distortion)
    anchors = {}
    results = {}
    for case in test_cases:
        data, raw, stu = cache_with_full_q(test_ids, case, predict=predict)
        sharp_item = probe.feature(data, {'sharp': maps_from_raw(raw, 'sharp')}, 'sharp')
        # Compute sharp once per case
        sharp_res = eval_std(models['sharp'], sharp_item, len(test_ids), case, anchors.setdefault(('sharp', 'all'), {}))
        results[('sharp', 'all', case)] = sharp_res
        for dist in distortions:
            m_maps = {gm: maps_from_raw(raw, gm, dist, stu) for gm in ('clipped', 'bregman', 'coherent')}
            m_items = {gm: probe.feature(data, {gm: m_maps[gm]}, gm) for gm in m_maps}
            for m in ('clipped', 'bregman', 'coherent'):
                res = eval_std(models[m], m_items[m], len(test_ids), case, anchors.setdefault((m, dist), {}))
                results[(m, dist, case)] = res
            for dm, src_k in (('bregman_decoupled', 'bregman'), ('coherent_decoupled', 'coherent')):
                res_dec = eval_decoupled(models[dm], sharp_item, m_items[src_k],
                                         len(test_ids), case, anchors.setdefault((dm, dist), {}))
                results[(dm, dist, case)] = res_dec
            if case in ('bend', 'transverse'):
                def line(m):
                    h = results[(m, dist, case)][case].sum(1)
                    sc = s.metrics(h)
                    ex = ''
                    if case in EDITS:
                        r = results[(m, dist, case)]
                        b = 100 * r[f'{case}_both_correct_paired'].sum(1).mean() / r[f'{case}_both_correct_total'].sum()
                        sp = 100 * r[f'{case}_spill_paired'].sum(1).mean() / r[f'{case}_spill_total'].sum()
                        ex = f' both={b:.2f} spill={sp:.2f}'
                    return f'{m}={sc["miou"].mean():.2f}(m={sc["motorcycle"].mean():.2f}){ex}'
                print(f'TOL {case:10s} {dist:8s} | ' + ' | '.join(line(m) for m in methods[1:]), flush=True)
            del m_maps, m_items
        del data, raw, stu, sharp_item

    for case in test_cases:
        ref = results[('sharp', 'all', case)]
        for dist in distortions:
            for m in ('clipped', 'bregman', 'coherent', 'bregman_decoupled', 'coherent_decoupled'):
                cand = results[(m, dist, case)]
                st = s.paired_metrics(ref[case], cand[case])
                if case in EDITS:
                    for label in ('both_correct', 'spill'):
                        st[label] = c.suite.paired_change(ref, cand, f'{case}_{label}')
                for metric in ('miou', 'geometry', 'road', 'sidewalk', 'motorcycle', 'pedestrian',
                               'both_correct', 'spill'):
                    if metric not in st or st[metric]['interval'] is None:
                        continue
                    v = st[metric]
                    rows_out.append([case, dist, m, metric,
                                     f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                     f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                     *[f'{x:.5f}' for x in v['seeds']]])

    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'distortion', 'method', 'metric', 'sharp', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        w.writerows(rows_out)


def run_holdout(folder, out_csv):
    train_ids, test_ids = HOLDOUT_TRAIN, HOLDOUT_TEST
    data, raw, _ = cache_with_full_q(train_ids, 'train', predict=None)
    items = {m: probe.feature(data, {m: maps_from_raw(raw, m)}, m)
             for m in ('sharp', 'clipped', 'bregman', 'coherent')}
    models = {m: probe.g.road.fit(items[m]) for m in ('sharp', 'clipped', 'bregman', 'coherent')}
    models['bregman_decoupled'] = [fit_decoupled(items['sharp'], items['bregman'], seed,
                                                 base_net=models['sharp'][seed], freeze_trunk=True)
                                   for seed in range(3)]
    models['coherent_decoupled'] = [fit_decoupled(items['sharp'], items['coherent'], seed,
                                                  base_net=models['sharp'][seed], freeze_trunk=True)
                                    for seed in range(3)]
    print('Fitted all holdout models on 393000..393047', flush=True)
    del data, raw, items

    methods = ('sharp', 'clipped', 'bregman', 'coherent', 'bregman_decoupled', 'coherent_decoupled')
    anchors = {m: {} for m in methods}
    results = {m: {} for m in methods}
    for case in CASES:
        data, raw, _ = cache_with_full_q(test_ids, case, predict=None)
        m_items = {m: probe.feature(data, {m: maps_from_raw(raw, m)}, m)
                   for m in ('sharp', 'clipped', 'bregman', 'coherent')}
        for m in ('sharp', 'clipped', 'bregman', 'coherent'):
            results[m].update(eval_std(models[m], m_items[m], len(test_ids), case, anchors[m]))
        for dm, src_k in (('bregman_decoupled', 'bregman'), ('coherent_decoupled', 'coherent')):
            results[dm].update(eval_decoupled(models[dm], m_items['sharp'], m_items[src_k],
                                              len(test_ids), case, anchors[dm]))
        for m in methods:
            sc = s.metrics(results[m][case].sum(1))
            ex = ''
            if case in EDITS:
                b = 100 * results[m][f'{case}_both_correct_paired'].sum(1).mean() / results[m][f'{case}_both_correct_total'].sum()
                sp = 100 * results[m][f'{case}_spill_paired'].sum(1).mean() / results[m][f'{case}_spill_total'].sum()
                ex = f' both={b:.2f} spill={sp:.2f}'
            print(f'HOLD {case:10s} {m:24s} miou={sc["miou"].mean():.3f} '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'geo={sc["geometry"].mean():.2f}{ex}', flush=True)
        del data, raw, m_items

    np.savez_compressed(folder / 'holdout_all.npz',
                        **{f'{m}__{k}': v for m, d in results.items() for k, v in d.items()})

    pairs = [('sharp', m) for m in methods[1:]] + [('clipped', m) for m in ('bregman', 'coherent', 'bregman_decoupled', 'coherent_decoupled')]
    rows_out = []
    for case in CASES:
        for ref, alt in pairs:
            a, b = results[ref], results[alt]
            st = s.paired_metrics(a[case], b[case])
            if case in EDITS:
                for label in ('both_correct', 'spill'):
                    st[label] = c.suite.paired_change(a, b, f'{case}_{label}')
            for metric in ('miou', 'geometry', 'road', 'sidewalk', 'motorcycle', 'pedestrian',
                           'barrier', 'car', 'truck', 'wall', 'vegetation', 'both_correct', 'spill'):
                if metric not in st or st[metric]['interval'] is None:
                    continue
                v = st[metric]
                rows_out.append([case, ref, alt, metric,
                                 f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                 f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                 *[f'{x:.5f}' for x in v['seeds']]])

    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        w.writerows(rows_out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--mode', choices=('tolerance', 'holdout', 'both'), default='both')
    ap.add_argument('--tol-csv', type=Path, default=Path('experiment_reports/coherent_ground_tolerance.csv'))
    ap.add_argument('--holdout-csv', type=Path, default=Path('experiment_reports/coherent_ground_holdout.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.mode in ('tolerance', 'both'):
        run_tolerance(args.folder, args.tol_csv)
    if args.mode in ('holdout', 'both'):
        run_holdout(args.folder, args.holdout_csv)
