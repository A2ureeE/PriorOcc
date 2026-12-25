"""Validate Pillar 3: Visibility-shadow, height moments & 2-band vertical semantic lifting.

Directly attacks the dominant 3D error modes from occ_errors.md:
  - 63.9% missed-occupied (empty predictions on real surfaces)
  - 91.2% occluded-road (road misclassified as sidewalk in occlusion shadow)

Tests on TWO fresh disjoint splits:
  - Dev/ablation: 401000..401047 train / 402000..402063 test
  - Confirm:      403000..403047 train / 404000..404063 test

Includes strict matched-width controls (identical parameter count with extra
channels zeroed) and frozen-weight negative controls (vis_flip, height_swap).
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


fp = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_semantic_footprint.py'))))
s, r, foot, probe, m = fp.s, fp.r, fp.foot, fp.probe, fp.m
vh = SimpleNamespace(**runpy.run_path(str(s.PLUGIN / 'models/model_utils/visibility_height.py')))
tol = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_subrow_tolerance.py'))))

DEV_TRAIN, DEV_TEST = range(401000, 401048), range(402000, 402064)
CFM_TRAIN, CFM_TEST = range(403000, 403048), range(404000, 404064)
ROAD, WALK, MOTO, PED, FREE = 11, 13, 6, 7, 17
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
# Feature layout (57 channels total for full):
#   [0..35]  = exact original 36 channels (context 2 + plus 17 + minus 17)
#   [36..39] = (vis_low, vis_high, z_mean, z_std)
#   [40..56] = height-signed 17-class semantic contrast (elevated - ground)
BASE_W, GEO_W, BAND_W = 36, 4, 17
FULL_W = BASE_W + GEO_W + BAND_W  # 57


class WideReadout(nn.Module):
    """Parameter-matched readout accepting up to 57 channels per BEV column.

    Preserves the exact same hidden widths (32 -> 64 -> NZ*18) as Readout so
    extra-parameter gains can be isolated via `matched_zero` control.
    """
    def __init__(self, width=FULL_W):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 9, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.Softplus(),
            nn.Linear(64, s.NZ * 18))
        self.register_buffer('offsets', torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1)
                                                      for j in (-1, 0, 1)]))

    def forward(self, data, rows):
        loc = data.col[rows]
        unique, inverse = loc.unique(return_inverse=True)
        patch = data.features[unique[:, None] + self.offsets]
        x = self.layers(patch.flatten(1))
        return x.view(-1, s.NZ, 18)[inverse, data.target[rows, 0]]


def fit_wide(data, seed, steps=1000):
    torch.manual_seed(seed)
    net = WideReadout(data.features.size(-1))
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        score = net(data, idxs)
        loss = F.cross_entropy(score, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (mu, var) in zip(params, moments):
                mu.lerp_(w.grad, .1)
                var.lerp_(w.grad.square(), .001)
                lr = .004 * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)
    return net.eval()


def lift_with_vh(points, d, q, context, assignment, offsets, *, use_nucleus=False,
                 use_full_tri=True):
    """Triangular footprint lifting + exact visibility-shadow, height moments & 2-band semantics."""
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)  # [1, D, H, W, 3]
    sides = r.surface_sides(d)
    if use_nucleus:
        # Run excess-nucleus mask while keeping live_z & live_rank aligned
        p = d.float()
        _, D, H, W = p.shape
        scores = foot.priority(p, assignment, sides, 'conditional')
        keep = (p > (1. / D)) | (sides.abs() > (0.4 / D))
        keep.scatter_(1, scores.argmax(1, keepdim=True), True)
        cap = max(1, D // 3)
        if cap < D and (keep.sum(1).max().item() > cap):
            k_sel = scores.topk(cap, dim=1, sorted=False).indices
            keep = keep & torch.zeros_like(keep).scatter_(1, k_sel, True)
        live_d = torch.where(keep.flatten())[0]
        hw = H * W
        pix_d = live_d % hw
        pts_d = xyz.float().reshape(-1, 3).index_select(0, live_d)
        (x0, x1, dx), (y0, y1, dy), (z0, z1, _) = (s.GRID[k] for k in 'xyz')
        nx, ny = s.NX, s.NY
        x, y, z = pts_d.unbind(-1)
        u, v = (x - x0) / dx - .5, (y - y0) / dy - .5
        left, top = u.floor(), v.floor()
        a, b = u - left, v - top
        i, j = left.int(), top.int()
        right, bottom = a > .5, b > .5
        a, b = torch.where(right, 1 - a, a), torch.where(bottom, 1 - b, b)
        cx, cy = i + right.int(), j + bottom.int()
        mass = torch.stack((1 - a - b, a, b), 1)
        xs = torch.stack((cx, i + (~right).int(), cx), 1)
        ys = torch.stack((cy, cy, j + (~bottom).int()), 1)
        inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny) & ((z >= z0) & (z < z1))[:, None]
        s_row, s_col = torch.where(inside)
        live_ds = live_d.index_select(0, s_row)
        pix_s = pix_d.index_select(0, s_row)
        bev_s = (ys * nx + xs)[s_row, s_col].long()
        w_s = mass[s_row, s_col]
        pts_live = pts_d.index_select(0, s_row)
        p_s = p.flatten().index_select(0, live_ds)
        rank_s = assignment.rank.flatten().index_select(0, live_ds)
        sd_s = sides.flatten().index_select(0, live_ds)
        hits_s = w_s * p_s
        ord_s = hits_s * rank_s
        sw_s = w_s * sd_s
        dr = torch.arange(len(bev_s), dtype=torch.int32)

        def reduce(wt, feat):
            return s.pool(wt.reshape(1, 1, -1, 1, 1), feat.permute(0, 2, 3, 1),
                          dr, pix_s.int(), bev_s.int(), (1, 1, s.NY, s.NX, feat.size(1)),
                          None, None).squeeze(2)
    else:
        f = foot.footprint(xyz, d, assignment, sides, s.GRID, 'conditional', triangle=True)
        live = torch.where(f.index.flatten() >= 0)[0]
        bev_s = f.index.flatten()[live].long()
        hw = q.size(-2) * q.size(-1)
        pix_s = live % hw
        width = f.index.size(1)
        # Recompute exact z and rank for each of the k=29 selected depths!
        k = max(1, d.size(1) // 3)
        sel = foot.priority(d.float(), assignment, sides, 'conditional').topk(k, dim=1, sorted=False).indices
        pts_sel = xyz.gather(1, sel[..., None].expand(-1, -1, -1, -1, 3))  # [1, k, H, W, 3]
        # Repeat across 3 triangular sites (matches footprint.flatten(1, 2))
        pts_rep = pts_sel[:, :, None].expand(-1, -1, 3, -1, -1, -1).flatten(1, 2).reshape(-1, 3)
        pts_live = pts_rep.index_select(0, live)
        rank_sel = assignment.rank.gather(1, sel)[:, :, None].expand(-1, -1, 3, -1, -1).flatten(1, 2).flatten()
        rank_s = rank_sel.index_select(0, live)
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
    geo4, h_band = vh.site_visibility_height(
        pts_live, hits_s, rank_s, bev_s, s.NY, s.NX, prior_flat, pix_s,
        z_split=1.2, z_range=(-1.0, 5.4), band_split=0.6, band_scale=0.35, side_w=sw_s)
    # Return full 57-ch tensor: [2 context, 17 plus, 17 minus, 4 geo, 17 h_band]
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    return torch.cat((out_base, geo4, h_band), 1), column


def build_dataset(ids, case, *, use_nucleus=False):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    extra_feats = []

    def angular(points, depth, semantic, context, assignment, offsets):
        feat57, col = lift_with_vh(points, depth, semantic, context, assignment, offsets,
                                   use_nucleus=use_nucleus)
        extra_feats.append(F.pad(feat57[0, BASE_W:], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return feat57[:, :BASE_W], col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=lambda seed, d, q: r.directional_split(d, q),
                     lift_override=angular)
    ext = torch.cat(extra_feats).flatten(0, 1)  # [N_col, 21]
    full_feat = torch.cat((data.features, ext), dim=1)
    return SimpleNamespace(features=full_feat, col=data.col, target=data.target,
                           counts=data.counts, height=None, joint=False)


def mask_features(data, variant):
    """Select active feature subsets at identical FULL_W=57 width (matched params!)."""
    f = data.features.clone()
    if variant == 'base_wide':
        f[:, BASE_W:] = 0.
    elif variant == 'vis_only':
        f[:, BASE_W + 2:] = 0.
    elif variant == 'moments_only':
        f[:, BASE_W:BASE_W + 2] = 0.
        f[:, BASE_W + GEO_W:] = 0.
    elif variant == 'band_only':
        f[:, BASE_W:BASE_W + GEO_W] = 0.
    elif variant == 'vis_moments':
        f[:, BASE_W + GEO_W:] = 0.
    elif variant == 'vis_flip':
        f[:, BASE_W:BASE_W + 2] = -f[:, BASE_W:BASE_W + 2]
    elif variant == 'height_swap':
        f[:, BASE_W + GEO_W:] = -f[:, BASE_W + GEO_W:]
    elif variant == 'full':
        pass
    else:
        raise ValueError(variant)
    return SimpleNamespace(features=f, col=data.col, target=data.target,
                           counts=data.counts, height=None, joint=False)


@torch.no_grad()
def eval_model(nets, item, count, case, anchor, strata=None):
    truth = item.target[:, 1]
    preds = torch.stack([torch.cat([net(item, idx).argmax(1)
                                    for idx in torch.arange(len(truth)).split(16384)]) for net in nets])
    hist = np.stack([probe.g.histograms(item, y, count) for y in preds])
    out = {case: hist}
    # Occluded-road IoU when strata supplied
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
        anchor.update(truth=truth, pred=preds, col=item.col, z=item.target[:, 0])
    if case in ('transverse', 'reverse'):
        masks = tol.thin.edit_masks(anchor['truth'], truth, anchor['pred'], preds, case == 'reverse')
        scene = item.col // ((s.NX + 2) * (s.NY + 2))
        for label, (valid, ok) in masks.items():
            out[f'{case}_{label}_total'] = torch.bincount(scene[valid], minlength=count).numpy()
            out[f'{case}_{label}_paired'] = np.stack([torch.bincount(scene[valid & hit], minlength=count)
                                                      for hit in ok])
    return out


def run_split(train_ids, test_ids, out_csv, *, use_nucleus=False, tag='dev'):
    tr_full = build_dataset(train_ids, 'train', use_nucleus=False)
    fit_variants = ('base_wide', 'vis_only', 'moments_only', 'band_only', 'vis_moments', 'full')
    models = {}
    for v in fit_variants:
        d_v = mask_features(tr_full, v)
        models[v] = [fit_wide(d_v, seed, steps=1000) for seed in range(3)]
        print(f'[{tag}] Fitted {v}', flush=True)
    del tr_full

    eval_specs = [
        ('base_wide', 'base_wide', 'base_wide', False),
        ('vis_only', 'vis_only', 'vis_only', False),
        ('moments_only', 'moments_only', 'moments_only', False),
        ('band_only', 'band_only', 'band_only', False),
        ('vis_moments', 'vis_moments', 'vis_moments', False),
        ('full', 'full', 'full', False),
        ('vis_flip', 'full', 'vis_flip', False),
        ('height_swap', 'full', 'height_swap', False),
        ('matched_zero', 'full', 'base_wide', False),
    ]
    if use_nucleus:
        eval_specs.append(('full_nucleus', 'full', 'full', True))

    results = {name: {} for name, _, _, _ in eval_specs}
    anchors = {name: {} for name, _, _, _ in eval_specs}
    for case in CASES:
        te_full = build_dataset(test_ids, case, use_nucleus=False)
        te_nuc = build_dataset(test_ids, case, use_nucleus=True) if use_nucleus else None
        strata = tol.voxel_strata(te_full, test_ids) if case == 'bend' else None
        for name, m_key, v_key, nuc in eval_specs:
            item = mask_features(te_nuc if nuc else te_full, v_key)
            res = eval_model(models[m_key], item, len(test_ids), case, anchors[name], strata)
            results[name].update(res)
            sc = s.metrics(res[case].sum(1))
            miss_pct = 100. * sc['missed'].mean() / max(sc['missed'].mean() + res[case].sum(1)[:, :17, :17].sum((1, 2)).mean(), 1.)
            occ_s = ''
            if case == 'bend' and 'bend_occ_road' in res:
                oc = res['bend_occ_road'].mean(0)
                occ_s = f' occ_road={100*oc[0]/max(oc[1],1):.2f}'
            ex = ''
            if case in ('transverse', 'reverse'):
                b = 100 * res[f'{case}_both_correct_paired'].sum(1).mean() / res[f'{case}_both_correct_total'].sum()
                sp = 100 * res[f'{case}_spill_paired'].sum(1).mean() / res[f'{case}_spill_total'].sum()
                ex = f' b={b:.1f} sp={sp:.2f}'
            print(f'[{tag}] {case:10s} {name:14s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} miss={miss_pct:.1f}% '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f}{occ_s}{ex}',
                  flush=True)
            del item
        del te_full, te_nuc

    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['split', 'case', 'reference', 'candidate', 'metric', 'before', 'after',
                    'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        pairs = [('base_wide', name) for name, _, _, _ in eval_specs[1:]]
        pairs += [(ctrl, 'full') for ctrl in ('vis_flip', 'height_swap', 'matched_zero')]
        for case in CASES:
            for ref, alt in pairs:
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
                    w.writerow([tag, case, ref, alt, metric,
                                f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                *[f'{x:.5f}' for x in v['seeds']]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('dev', 'confirm', 'both'), default='dev')
    ap.add_argument('--nucleus', action='store_true')
    ap.add_argument('--dev-csv', type=Path, default=Path('experiment_reports/visibility_height_ablation.csv'))
    ap.add_argument('--cfm-csv', type=Path, default=Path('experiment_reports/visibility_height_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.mode in ('dev', 'both'):
        run_split(DEV_TRAIN, DEV_TEST, args.dev_csv, use_nucleus=args.nucleus, tag='dev')
    if args.mode in ('confirm', 'both'):
        run_split(CFM_TRAIN, CFM_TEST, args.cfm_csv, use_nucleus=args.nucleus, tag='confirm')
