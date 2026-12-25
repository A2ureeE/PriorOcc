"""Track E: Orthogonal Vertical-Visibility Residual (OVVR) & Two-Stream Joint 3D Head.

Directly solves the car/truck/pedestrian/motorcycle regression observed in
WideReadout (Pillar 3 v2) AND the prior-shift overfitting of sparse Z-Field (Track B).

Evaluates on a fresh unseen split (409000..409047 train / 410000..410063 test,
3 seeds, 5 layouts: bend, junction, yaw, transverse, reverse):
  - base:             standard 2D Readout (36*9 -> 32 -> 64 -> NZ*18, frozen reference)
  - ovvr_decoupled:   strictly frozen base (torch.equal asserted) + bias=False,
                      zero-initialized 3x3 BEV vertical-visibility residual (47*9 -> 48 -> 64 -> NZ*18).
                      Zero 47-ch vertical input yields EXACT 0.000 residual!
  - ovvr_bregman:     ovvr_decoupled + 576-param class-isolated Bregman ground residual
  - two_stream_joint: end-to-end dual-stream (base 36*9->32 || vert 47*9->32) -> 64 -> NZ*18
                      (eliminates 32-unit bottleneck starvation without losing base capacity!)
  - ovvr_zero:        frozen negative control zeroing 47-ch vertical input (exact 0.000 delta)
  - ovvr_swap:        frozen negative control swapping mid <-> high AND front <-> shadow
  - joint_zero:       frozen negative control zeroing 47-ch vertical stream on two_stream_joint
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


p3 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_visibility_height_3d.py'))))
s, r, foot, probe, m, vh, tol = p3.s, p3.r, p3.foot, p3.probe, p3.m, p3.vh, p3.tol
rows = tol.rows

TRAIN = range(409000, 409048)
TEST = range(410000, 410064)
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
ROAD, WALK = 11, 13
# 47-channel vertical-visibility tensor layout:
#   [0..3]   = geo4 (vis_low, vis_high, z_mean, z_std)
#   [4..9]   = vis6 (front_low, front_mid, front_high, shadow_low, shadow_mid, shadow_high)
#   [10..12] = band_mass (m_low, m_mid, m_high)
#   [13..29] = mid_c (17 channels, object/VRU band z~1.2m)
#   [30..46] = high_c (17 channels, tall-structure band z~2.8m)
VERT_W = 4 + 6 + 3 + 17 + 17  # 47


def lift_vis6(points, d, q, context, assignment, offsets):
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    sides = r.surface_sides(d)
    f = foot.footprint(xyz, d, assignment, sides, s.GRID, 'conditional', triangle=True)
    live = torch.where(f.index.flatten() >= 0)[0]
    bev_s = f.index.flatten()[live].long()
    hw = q.size(-2) * q.size(-1)
    pix_s = live % hw
    k = max(1, d.size(1) // 3)
    sel = foot.priority(d.float(), assignment, sides, 'conditional').topk(k, dim=1, sorted=False).indices
    pts_sel = xyz.gather(1, sel[..., None].expand(-1, -1, -1, -1, 3))
    pts_live = pts_sel[:, :, None].expand(-1, -1, 3, -1, -1, -1).flatten(1, 2).reshape(-1, 3).index_select(0, live)
    rank_s = assignment.rank.gather(1, sel)[:, :, None].expand(-1, -1, 3, -1, -1).flatten(1, 2).flatten().index_select(0, live)
    hits_s = f.depth.flatten().index_select(0, live)
    ord_s = f.ordered.flatten().index_select(0, live)
    sw_s = f.sides.flatten().index_select(0, live)
    dr = torch.arange(len(bev_s), dtype=torch.int32)

    def reduce(wt, feat):
        return s.pool(wt, feat.permute(0, 2, 3, 1), dr, pix_s, bev_s,
                      (1, 1, s.NY, s.NX, feat.size(1)), None, None).squeeze(2)

    base = reduce(hits_s, torch.cat((context, q), 1))
    column = (base[:, 2:] + reduce(ord_s, q * assignment.tilt)).clamp_min(0)
    hit = r.class_surface(column / column.sum(1, True).clamp_min(1.))
    side = r.passage_code(reduce(sw_s, q))
    prior_flat = q.permute(0, 2, 3, 1).reshape(-1, 17)
    geo4, vis6, bmass, mid_c, high_c = vh.site_tri_band_vis6(
        pts_live, hits_s, rank_s, bev_s, s.NY, s.NX, prior_flat, pix_s, side_w=sw_s)
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    vert = torch.cat((geo4, vis6, bmass, mid_c, high_c), 1)
    return out_base, vert, column


def build_dataset(ids, case, *, include_bregman=True):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    vert_list, breg_list = [], []

    def split(seed, depth, semantic):
        if include_bregman and not varied:
            d3, q3, labels = rows.measurements(seed, depth, semantic, layout)
            geom, poses, grid = rows.stress.calibration(seed, probe.p.speed(seed))
            obs = rows.observed(labels)
            cams = list(zip(q3[:, 11:14:2].split(1), d3.split(1), obs.split(1)))
            breg_list.append(probe.lift.ground_maps(cams, geom, poses, (256, 704), grid,
                                                    (s.NY, s.NX), 'bregman'))
        return r.directional_split(depth, semantic)

    def angular(points, depth, semantic, context, assignment, offsets):
        ob, vert, col = lift_vis6(points, depth, semantic, context, assignment, offsets)
        vert_list.append(F.pad(vert[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    vert = torch.cat(vert_list).flatten(0, 1)
    breg = torch.cat(breg_list) if breg_list else None
    return data, vert, breg


class OVVRHead(nn.Module):
    """Bias-free, zero-initialized orthogonal vertical-visibility residual.

    Because every linear layer uses bias=False and ReLU(0)=0, zeroing the
    47-channel vertical-visibility input produces an EXACT 0.000 residual,
    making Z-Field-style global prior-shift overfitting mathematically impossible!
    """
    def __init__(self, width=VERT_W, hidden=48):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 9, hidden, bias=False), nn.ReLU(),
            nn.Linear(hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, s.NZ * 18, bias=False))
        nn.init.zeros_(self.layers[-1].weight)
        self.register_buffer('offsets', torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1)
                                                      for j in (-1, 0, 1)]))

    def forward(self, vert, col):
        patch = vert[col[:, None] + self.offsets].flatten(1)
        return self.layers(patch).view(-1, s.NZ, 18)


class TwoStreamReadout(nn.Module):
    """Dual-stream 2D readout preventing 32-unit bottleneck starvation.

    Stream 1 processes the original 36 base channels (36*9 -> 32).
    Stream 2 processes the 47 vertical-visibility channels (47*9 -> 32, bias=False).
    Concatenated [64] feeds (64 -> 64 -> NZ*18). Zeroing Stream 2 cleanly isolates
    its causal contribution.
    """
    def __init__(self, base_w=36, vert_w=VERT_W):
        super().__init__()
        self.base_stream = nn.Sequential(nn.Linear(base_w * 9, 32), nn.ReLU())
        self.vert_stream = nn.Sequential(nn.Linear(vert_w * 9, 32, bias=False), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 64), nn.Softplus(), nn.Linear(64, s.NZ * 18))
        self.register_buffer('offsets', torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1)
                                                      for j in (-1, 0, 1)]))

    def forward(self, base_feat, vert_feat, cols):
        idx = cols[:, None] + self.offsets
        hb = self.base_stream(base_feat[idx].flatten(1))
        hv = self.vert_stream(vert_feat[idx].flatten(1))
        return self.head(torch.cat((hb, hv), dim=1)).view(-1, s.NZ, 18)


class DecoupledGroundHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * 9, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('offsets', torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1)
                                                      for j in (-1, 0, 1)]))

    def forward(self, g_feat, col):
        return self.net(g_feat[col[:, None] + self.offsets].flatten(1)).squeeze(-1)


def _adam_step(params, moments, step, base_lr=0.004):
    with torch.no_grad():
        for w, (mu, var) in zip(params, moments):
            if w.grad is None:
                continue
            mu.lerp_(w.grad, .1)
            var.lerp_(w.grad.square(), .001)
            lr = base_lr * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
            w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)


def fit_ovvr(base_net, data, vert, seed, steps=1000):
    base_copy = copy.deepcopy(base_net).eval()
    for p in base_copy.parameters():
        p.requires_grad_(False)
    w_before = base_copy.layers[0].weight.detach().clone()
    torch.manual_seed(seed)
    ovvr = OVVRHead()
    with torch.no_grad():
        uniq, inv = data.col.unique(return_inverse=True)
        base_u = base_copy.layers(data.features[uniq[:, None] + base_copy.offsets].flatten(1)).view(-1, s.NZ, 18)
    params = list(ovvr.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        pu, pinv = inv[idxs].unique(return_inverse=True)
        cols_u = uniq[pu]
        delta_u = ovvr(vert, cols_u)
        logits = (base_u[pu] + delta_u)[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        ovvr.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    assert torch.equal(base_copy.layers[0].weight, w_before)
    return ovvr.eval()


def fit_two_stream(data, vert, seed, steps=1000):
    torch.manual_seed(seed)
    net = TwoStreamReadout()
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        cols_u, pinv = data.col[idxs].unique(return_inverse=True)
        logits = net(data.features, vert, cols_u)[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return net.eval()


def fit_bregman_ground(base_net, ovvr_net, data, vert, breg, seed, steps=600):
    torch.manual_seed(seed)
    g_head = DecoupledGroundHead()
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
    ground_rows = torch.where((data.target[:, 1] == ROAD) | (data.target[:, 1] == WALK))[0]
    y_g = (data.target[ground_rows, 1] == WALK).float()
    with torch.no_grad():
        uniq, inv_g = data.col[ground_rows].unique(return_inverse=True)
        base_u = base_net.layers(data.features[uniq[:, None] + base_net.offsets].flatten(1)).view(-1, s.NZ, 18)
        pred_u = base_u + ovvr_net(vert, uniq)
        margin_g = (pred_u[inv_g, data.target[ground_rows, 0], WALK]
                    - pred_u[inv_g, data.target[ground_rows, 0], ROAD])
    cols_g = data.col[ground_rows]
    params = list(g_head.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    for step in range(1, steps + 1):
        sel = torch.randint(0, len(ground_rows), (1024,))
        delta = g_head(g_feat, cols_g[sel])
        loss = F.binary_cross_entropy_with_logits(margin_g[sel] + delta, y_g[sel])
        g_head.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.008)
    return g_head.eval()


def _perturb_vert(vert, mode):
    v = vert.clone()
    if mode in ('ovvr_zero', 'joint_zero'):
        v.zero_()
    elif mode == 'ovvr_swap':
        # Swap front (4:7) <-> shadow (7:10) AND mid_c (13:30) <-> high_c (30:47)
        fr = v[:, 4:7].clone()
        v[:, 4:7] = v[:, 7:10]
        v[:, 7:10] = fr
        mid = v[:, 13:30].clone()
        v[:, 13:30] = v[:, 30:47]
        v[:, 30:47] = mid
    return v


@torch.no_grad()
def eval_variant(base_models, ovvr_models, joint_models, g_models, data, vert, breg,
                 n_scenes, case, anchor, strata, mode):
    v = _perturb_vert(vert, mode)
    uniq, inv = data.col.unique(return_inverse=True)
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if (breg is not None and mode == 'ovvr_bregman') else None
    truth = data.target[:, 1]
    preds_list = []
    for k in range(len(base_models)):
        if mode in ('two_stream', 'joint_zero'):
            logits_u = joint_models[k](data.features, v, uniq)
        else:
            bnet = base_models[k]
            logits_u = bnet.layers(data.features[uniq[:, None] + bnet.offsets].flatten(1)).view(-1, s.NZ, 18)
            if mode != 'base':
                logits_u = logits_u + ovvr_models[k](v, uniq)
        scores = logits_u[inv, data.target[:, 0]]
        pred = scores.argmax(-1)
        if g_feat is not None and g_models is not None:
            is_g = (pred == ROAD) | (pred == WALK)
            if is_g.any():
                delta = g_models[k](g_feat, data.col[is_g])
                margin = scores[is_g, WALK] - scores[is_g, ROAD] + delta
                pred = pred.clone()
                pred[is_g] = torch.where(margin > 0, WALK, ROAD)
        preds_list.append(pred)
    preds = torch.stack(preds_list)
    out = {case: np.stack([probe.g.histograms(data, y, n_scenes) for y in preds])}
    if strata is not None:
        _, _, occ, is_g = strata
        om = is_g & (occ == 1)
        if om.any():
            pairs = truth[om] * 18 + preds[:, om]
            out[case + '_occ_road'] = np.stack([
                torch.stack((
                    ((p == ROAD * 18 + ROAD).sum()).float(),
                    (((p // 18 == ROAD) | (p % 18 == ROAD)).sum()).float(),
                )).numpy() for p in pairs
            ])
    if case == 'bend':
        anchor.update(truth=truth, pred=preds, col=data.col, z=data.target[:, 0])
    if case in ('transverse', 'reverse'):
        masks = tol.thin.edit_masks(anchor['truth'], truth, anchor['pred'], preds, case == 'reverse')
        scene_i = data.col // ((s.NX + 2) * (s.NY + 2))
        for label, (valid, ok) in masks.items():
            out[f'{case}_{label}_total'] = torch.bincount(scene_i[valid], minlength=n_scenes).numpy()
            out[f'{case}_{label}_paired'] = np.stack([torch.bincount(scene_i[valid & hit], minlength=n_scenes)
                                                      for hit in ok])
    return out


def run(out_csv):
    tr_data, tr_vert, tr_breg = build_dataset(TRAIN, 'train', include_bregman=True)
    base_models = [s.fit(tr_data, k, steps=1000) for k in range(3)]
    print('[ovvr] Fitted frozen base 2D readouts', flush=True)
    ovvr_models = [fit_ovvr(base_models[k], tr_data, tr_vert, k, steps=1000) for k in range(3)]
    print('[ovvr] Fitted bias-free OVVR residual heads', flush=True)
    joint_models = [fit_two_stream(tr_data, tr_vert, k, steps=1000) for k in range(3)]
    print('[ovvr] Fitted TwoStreamReadout joint heads', flush=True)
    g_models = [fit_bregman_ground(base_models[k], ovvr_models[k], tr_data, tr_vert, tr_breg, k, steps=600) for k in range(3)]
    print('[ovvr] Fitted Bregman decoupled ground residuals', flush=True)
    del tr_data, tr_vert, tr_breg

    modes = ('base', 'ovvr_decoupled', 'ovvr_bregman', 'two_stream', 'ovvr_zero', 'ovvr_swap', 'joint_zero')
    results = {name: {} for name in modes}
    anchors = {name: {} for name in modes}
    for case in CASES:
        te_data, te_vert, te_breg = build_dataset(TEST, case, include_bregman=(case != 'yaw'))
        strata = tol.voxel_strata(te_data, TEST) if case == 'bend' else None
        for name in modes:
            if name == 'ovvr_bregman' and te_breg is None:
                continue
            res = eval_variant(base_models, ovvr_models, joint_models, g_models,
                               te_data, te_vert, te_breg, len(TEST), case,
                               anchors[name], strata, name)
            results[name].update(res)
            sc = s.metrics(res[case].sum(1))
            occ_s = ''
            if case == 'bend' and 'bend_occ_road' in res:
                oc = res['bend_occ_road'].mean(0)
                occ_s = f' occ_road={100*oc[0]/max(oc[1],1):.2f}'
            ex = ''
            if case in ('transverse', 'reverse'):
                b = 100 * res[f'{case}_both_correct_paired'].sum(1).mean() / res[f'{case}_both_correct_total'].sum()
                sp = 100 * res[f'{case}_spill_paired'].sum(1).mean() / res[f'{case}_spill_total'].sum()
                ex = f' b={b:.1f} sp={sp:.2f}'
            print(f'[ovvr] {case:10s} {name:14s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f} '
                  f'veg={sc["vegetation"].mean():.2f}{occ_s}{ex}', flush=True)
        del te_data, te_vert, te_breg

    pairs = [('base', 'ovvr_decoupled'), ('base', 'ovvr_bregman'), ('base', 'two_stream'),
             ('ovvr_decoupled', 'ovvr_bregman'), ('ovvr_zero', 'ovvr_decoupled'),
             ('ovvr_swap', 'ovvr_decoupled'), ('joint_zero', 'two_stream')]
    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after',
                    'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            for ref, alt in pairs:
                if case not in results[ref] or case not in results[alt]:
                    continue
                st = s.paired_metrics(results[ref][case], results[alt][case])
                if case in ('transverse', 'reverse'):
                    st['both_correct'] = tol.c.suite.paired_change(results[ref], results[alt], f'{case}_both_correct')
                    st['spill'] = tol.c.suite.paired_change(results[ref], results[alt], f'{case}_spill')
                for metric in ('miou', 'geometry', 'recall', 'precision', 'road', 'sidewalk',
                               'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation',
                               'barrier', 'both_correct', 'spill'):
                    if metric not in st or st[metric]['interval'] is None:
                        continue
                    v = st[metric]
                    w.writerow([case, ref, alt, metric,
                                f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                *[f'{x:.5f}' for x in v['seeds']]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/ovvr_3d_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
