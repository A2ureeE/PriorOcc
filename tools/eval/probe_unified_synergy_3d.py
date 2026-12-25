"""Track F: Unified Accuracy-Efficiency Synergy on fresh unseen split 411000/412000.

Combines ALL verified breakthroughs simultaneously:
  - Dual-budget `nucleus` lifting (h10: Hit-Nucleus p>1/D + Side-Support |sides|>0.4/D)
  - 47-channel `site_tri_band_vis6` (geo4 + vis6 + band_mass + mid_c + high_c)
  - Bias-free zero-initialized `OVVRHead` orthogonal residual
  - Dual-stream `TwoStreamReadout` (preventing 32-unit bottleneck starvation)
  - 576-param class-isolated Bregman ground residual

Compares apples-to-apples against full-budget 29-depth `tri_base`:
  - tri_base, nuc_base, nuc_ovvr_breg, nuc_twostream_ovvr_breg
  - Negative controls: ovvr_zero (exact 0.000 delta), ovvr_swap (swaps mid<->high & front<->shadow)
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


ovvr_mod = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ovvr_3d.py'))))
s, r, foot, probe, m, vh, tol = ovvr_mod.s, ovvr_mod.r, ovvr_mod.foot, ovvr_mod.probe, ovvr_mod.m, ovvr_mod.vh, ovvr_mod.tol
rows = tol.rows
OVVRHead = ovvr_mod.OVVRHead
TwoStreamReadout = ovvr_mod.TwoStreamReadout
DecoupledGroundHead = ovvr_mod.DecoupledGroundHead
_adam_step = ovvr_mod._adam_step

TRAIN = range(411000, 411048)
TEST = range(412000, 412064)
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
ROAD, WALK = 11, 13


def lift_dual_vis6(points, d, q, context, assignment, offsets):
    """Exact dual-budget h10 lifting + 47-ch vertical-visibility basis (no extra rays)."""
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    sides = r.surface_sides(d)
    p = d.float()
    _, D, H, W = p.shape
    rk, tl = assignment
    peak = torch.maximum(rk * tl.amax(1, True), rk * tl.amin(1, True))
    hs = p * (1. + peak)
    cap = max(1, D // 3)
    kh = p > (1.0 / D)
    kh.scatter_(1, hs.argmax(1, keepdim=True), True)
    if kh.sum(1).max().item() > cap:
        kh = kh & torch.zeros_like(kh).scatter_(1, hs.topk(cap, dim=1, sorted=False).indices, True)
    lh = torch.where(kh.flatten())[0]
    bev_h, w_h, pix_h, _, ld_h = foot._project_live_sites(xyz, lh, D, H * W, s.GRID, True)
    hits_h = w_h * p.flatten().index_select(0, ld_h)
    rk_h = rk.flatten().index_select(0, ld_h)
    ord_h = hits_h * rk_h
    pts_h = xyz.float().reshape(-1, 3).index_select(0, ld_h)
    dr_h = torch.arange(len(bev_h), dtype=torch.int32)
    base = s.pool(hits_h.reshape(1, 1, -1, 1, 1), torch.cat((context, q), 1).permute(0, 2, 3, 1),
                  dr_h, pix_h, bev_h, (1, 1, s.NY, s.NX, 19), None, None).squeeze(2)
    col = (base[:, 2:] + s.pool(ord_h.reshape(1, 1, -1, 1, 1), (q * tl).permute(0, 2, 3, 1),
                                dr_h, pix_h, bev_h, (1, 1, s.NY, s.NX, 17), None, None).squeeze(2)).clamp_min(0)
    sa = sides.abs()
    ks = sa > (0.4 / D)
    if ks.any() and ks.sum(1).max().item() > cap:
        ks = ks & torch.zeros_like(ks).scatter_(1, sa.topk(cap, dim=1, sorted=False).indices, True)
    ls = torch.where(ks.flatten())[0]
    bev_s, w_s, pix_s, _, ld_s = foot._project_live_sites(xyz, ls, D, H * W, s.GRID, True)
    sw_s = w_s * sides.flatten().index_select(0, ld_s)
    pts_s = xyz.float().reshape(-1, 3).index_select(0, ld_s)
    dr_s = torch.arange(len(bev_s), dtype=torch.int32)
    side = r.passage_code(s.pool(sw_s.reshape(1, 1, -1, 1, 1), q.permute(0, 2, 3, 1),
                                 dr_s, pix_s, bev_s, (1, 1, s.NY, s.NX, 17), None, None).squeeze(2))
    hit = r.class_surface(col / col.sum(1, True).clamp_min(1.))
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    prior_flat = q.permute(0, 2, 3, 1).reshape(-1, 17)
    geo4, _, bm, mc, hc = vh.site_tri_band_vis6(
        pts_h, hits_h, rk_h, bev_h.long(), s.NY, s.NX, prior_flat, pix_h.long(), side_w=None)
    vis6 = vh.side_vis6(pts_s, sw_s, bev_s.long(), s.NY, s.NX)
    vert = torch.cat((geo4, vis6, bm, mc, hc), 1)
    return out_base, vert, col


def build_dual_dataset(ids, case, *, include_bregman=True):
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
        ob, vert, col = lift_dual_vis6(points, depth, semantic, context, assignment, offsets)
        vert_list.append(F.pad(vert[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    return data, torch.cat(vert_list).flatten(0, 1), (torch.cat(breg_list) if breg_list else None)


def build_tri_dataset(ids, case):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=lambda seed, d, q: r.directional_split(d, q),
                     lift_override=lambda pts, d, q, ctx, assoc, offs: ovvr_mod.p3.fp.lift(
                         pts, d, q, ctx, assoc, offs, 'tri'))


def fit_ovvr_on_twostream(ts_net, data, vert, seed, steps=800):
    """Fit bias-free OVVR residual head on top of a frozen TwoStreamReadout."""
    ts_copy = copy.deepcopy(ts_net).eval()
    for p in ts_copy.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    ovvr = OVVRHead()
    with torch.no_grad():
        uniq, inv = data.col.unique(return_inverse=True)
        base_u = ts_copy(data.features, vert, uniq)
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
        logits = (base_u[pu] + ovvr(vert, uniq[pu]))[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        ovvr.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return ovvr.eval()


def fit_breg_on_logits(fn_logits, data, breg, seed, steps=600):
    torch.manual_seed(seed)
    g_head = DecoupledGroundHead()
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
    ground_rows = torch.where((data.target[:, 1] == ROAD) | (data.target[:, 1] == WALK))[0]
    y_g = (data.target[ground_rows, 1] == WALK).float()
    with torch.no_grad():
        uniq, inv_g = data.col[ground_rows].unique(return_inverse=True)
        pred_u = fn_logits(uniq)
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


@torch.no_grad()
def eval_pack(data, preds_list, n_scenes, case, anchor, strata):
    truth = data.target[:, 1]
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
    tr_tri = build_tri_dataset(TRAIN, 'train')
    tri_models = [s.fit(tr_tri, k, steps=1000) for k in range(3)]
    del tr_tri
    print('[syn] Fitted tri_base', flush=True)

    tr_nuc, tr_vert, tr_breg = build_dual_dataset(TRAIN, 'train', include_bregman=True)
    nuc_base = [s.fit(tr_nuc, k, steps=1000) for k in range(3)]
    ovvr_1 = [ovvr_mod.fit_ovvr(nuc_base[k], tr_nuc, tr_vert, k, steps=1000) for k in range(3)]
    ts_models = [ovvr_mod.fit_two_stream(tr_nuc, tr_vert, k, steps=1000) for k in range(3)]
    ovvr_ts = [fit_ovvr_on_twostream(ts_models[k], tr_nuc, tr_vert, k, steps=800) for k in range(3)]
    g1 = [fit_breg_on_logits(
        lambda u, k=k: nuc_base[k].layers(tr_nuc.features[u[:, None] + nuc_base[k].offsets].flatten(1)).view(-1, s.NZ, 18) + ovvr_1[k](tr_vert, u),
        tr_nuc, tr_breg, k) for k in range(3)]
    g_ts = [fit_breg_on_logits(
        lambda u, k=k: ts_models[k](tr_nuc.features, tr_vert, u) + ovvr_ts[k](tr_vert, u),
        tr_nuc, tr_breg, k) for k in range(3)]
    del tr_nuc, tr_vert, tr_breg
    print('[syn] Fitted all dual-nucleus unified heads', flush=True)

    names = ('tri_base', 'nuc_base', 'nuc_ovvr', 'nuc_ovvr_breg', 'nuc_ts_ovvr', 'nuc_ts_ovvr_breg', 'ovvr_zero', 'ovvr_swap')
    results = {n: {} for n in names}
    anchors = {n: {} for n in names}
    for case in CASES:
        te_tri = build_tri_dataset(TEST, case)
        te_nuc, te_vert, te_breg = build_dual_dataset(TEST, case, include_bregman=(case != 'yaw'))
        strata = tol.voxel_strata(te_nuc, TEST) if case == 'bend' else None
        uniq_t, inv_t = te_tri.col.unique(return_inverse=True)
        uniq_n, inv_n = te_nuc.col.unique(return_inverse=True)
        v_zero = torch.zeros_like(te_vert)
        v_swap = ovvr_mod._perturb_vert(te_vert, 'ovvr_swap')
        g_feat = F.pad(te_breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if te_breg is not None else None

        def apply_breg(scores, pred, gm, col):
            if g_feat is None:
                return pred
            is_g = (pred == ROAD) | (pred == WALK)
            if is_g.any():
                delta = gm(g_feat, col[is_g])
                margin = scores[is_g, WALK] - scores[is_g, ROAD] + delta
                pred = pred.clone()
                pred[is_g] = torch.where(margin > 0, WALK, ROAD)
            return pred

        with torch.no_grad():
            p_tri = [tri_models[k].layers(te_tri.features[uniq_t[:, None] + tri_models[k].offsets].flatten(1)).view(-1, s.NZ, 18)[inv_t, te_tri.target[:, 0]].argmax(-1) for k in range(3)]
            p_nb, p_o1, p_o1b, p_ts, p_tsb, p_z, p_sw = [], [], [], [], [], [], []
            for k in range(3):
                bu = nuc_base[k].layers(te_nuc.features[uniq_n[:, None] + nuc_base[k].offsets].flatten(1)).view(-1, s.NZ, 18)
                p_nb.append(bu[inv_n, te_nuc.target[:, 0]].argmax(-1))
                sc1 = (bu + ovvr_1[k](te_vert, uniq_n))[inv_n, te_nuc.target[:, 0]]
                pr1 = sc1.argmax(-1)
                p_o1.append(pr1)
                p_o1b.append(apply_breg(sc1, pr1, g1[k], te_nuc.col))
                scz = (bu + ovvr_1[k](v_zero, uniq_n))[inv_n, te_nuc.target[:, 0]]
                p_z.append(scz.argmax(-1))
                ts_u = ts_models[k](te_nuc.features, te_vert, uniq_n)
                scts = (ts_u + ovvr_ts[k](te_vert, uniq_n))[inv_n, te_nuc.target[:, 0]]
                prts = scts.argmax(-1)
                p_ts.append(prts)
                p_tsb.append(apply_breg(scts, prts, g_ts[k], te_nuc.col))
                scsw = (ts_models[k](te_nuc.features, v_swap, uniq_n) + ovvr_ts[k](v_swap, uniq_n))[inv_n, te_nuc.target[:, 0]]
                p_sw.append(scsw.argmax(-1))

        for name, d_obj, pl in (
            ('tri_base', te_tri, p_tri),
            ('nuc_base', te_nuc, p_nb),
            ('nuc_ovvr', te_nuc, p_o1),
            ('nuc_ovvr_breg', te_nuc, p_o1b),
            ('nuc_ts_ovvr', te_nuc, p_ts),
            ('nuc_ts_ovvr_breg', te_nuc, p_tsb),
            ('ovvr_zero', te_nuc, p_z),
            ('ovvr_swap', te_nuc, p_sw),
        ):
            if name.endswith('_breg') and g_feat is None:
                continue
            res = eval_pack(d_obj, pl, len(TEST), case, anchors[name], strata if d_obj is te_nuc else None)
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
            print(f'[syn] {case:10s} {name:16s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f} '
                  f'veg={sc["vegetation"].mean():.2f}{occ_s}{ex}', flush=True)
        del te_tri, te_nuc, te_vert, te_breg

    pairs = [('tri_base', 'nuc_base'), ('tri_base', 'nuc_ovvr'), ('tri_base', 'nuc_ovvr_breg'),
             ('tri_base', 'nuc_ts_ovvr'), ('tri_base', 'nuc_ts_ovvr_breg'),
             ('nuc_ovvr_breg', 'nuc_ts_ovvr_breg'), ('ovvr_zero', 'nuc_ovvr'),
             ('ovvr_swap', 'nuc_ts_ovvr')]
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
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/unified_synergy_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
