"""Validate unified Pillar 3 v2: 3-band mass-conserving vertical basis + vis/moments + Bregman ground.

Compares on a fresh unseen confirmation split (403000..403047 train / 404000..404063 test, 3 seeds):
  - base_wide:     standard tri footprint (extra channels zeroed, exact same param count)
  - band2_vh:      2-band vertical contrast + vis/moments (Pillar 3 v1)
  - tri_band_vh:   3-band mass-conserving vertical basis (ground/mid/high) + band mass + vis/moments
  - unified:       tri_band_vh + 3-frame Bregman ground lift (ground_lift='bregman')
  - tri_band_swap: frozen-weight negative control swapping mid <-> high semantic bands
  - unified_zero:  frozen-weight matched-width control zeroing all vertical/vis channels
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


p3 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_visibility_height_3d.py'))))
s, r, foot, probe, m, vh, tol = p3.s, p3.r, p3.foot, p3.probe, p3.m, p3.vh, p3.tol
rows = tol.rows

TRAIN = range(403000, 403048)
TEST = range(404000, 404064)
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
# Feature layout (77 channels total):
#   [0..35]  = base 36 channels (context 2 + plus 17 + minus 17)
#   [36..39] = geo4 (vis_low, vis_high, z_mean, z_std)
#   [40..42] = band_mass (m_low, m_mid, m_high)
#   [43..59] = mid_c (17 channels, object/VRU band z~1.2m)
#   [60..76] = high_c (17 channels, tall-structure band z~2.8m)
BASE_W = 36
EXT_W = 4 + 3 + 17 + 17  # 41
FULL_W = BASE_W + EXT_W  # 77


def lift_tri_band(points, d, q, context, assignment, offsets):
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
    geo4, bmass, mid_c, high_c = vh.site_tri_band_height(
        pts_live, hits_s, rank_s, bev_s, s.NY, s.NX, prior_flat, pix_s, side_w=sw_s)
    _, h2 = vh.site_visibility_height(
        pts_live, hits_s, rank_s, bev_s, s.NY, s.NX, prior_flat, pix_s, side_w=sw_s)
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    ext = torch.cat((geo4, bmass, mid_c, high_c), 1)
    return out_base, ext, h2, column


def build_dataset(ids, case, *, include_bregman=True):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    ext_list, h2_list, breg_list = [], [], []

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
        ob, ext, h2, col = lift_tri_band(points, depth, semantic, context, assignment, offsets)
        ext_list.append(F.pad(ext[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        h2_list.append(F.pad(h2[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    ext = torch.cat(ext_list).flatten(0, 1)
    h2 = torch.cat(h2_list).flatten(0, 1)
    breg = torch.cat(breg_list) if breg_list else None
    return data, ext, h2, breg


def pack_item(data, ext, h2, breg, variant):
    base = data.features.clone()
    if variant in ('unified', 'unified_zero') and breg is not None:
        plus, minus = base[:, 2:].chunk(2, 1)
        loc = [11, 13]
        side = (plus[:, loc] - minus[:, loc]) / 2.
        hit = r.class_surface(breg)
        codes = F.pad(hit, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
        plus[:, loc] = codes + side
        minus[:, loc] = codes - side
    e = ext.clone()
    if variant in ('base_wide', 'unified_zero'):
        e.zero_()
    elif variant == 'band2_vh':
        # Keep geo4 + put 2-band h2 in [7:24], zero remainder
        e[:, 4:] = 0.
        e[:, 7:24] = h2
    elif variant == 'tri_band_swap':
        # Swap mid (7:24) and high (24:41) semantic bands!
        mid = e[:, 7:24].clone()
        e[:, 7:24] = e[:, 24:41]
        e[:, 24:41] = mid
    elif variant not in ('tri_band_vh', 'unified'):
        raise ValueError(variant)
    return SimpleNamespace(features=torch.cat((base, e), dim=1), col=data.col,
                           target=data.target, counts=data.counts, height=None, joint=False)


def run(out_csv):
    tr_data, tr_ext, tr_h2, tr_breg = build_dataset(TRAIN, 'train', include_bregman=True)
    fit_variants = ('base_wide', 'band2_vh', 'tri_band_vh', 'unified')
    models = {}
    for v in fit_variants:
        item = pack_item(tr_data, tr_ext, tr_h2, tr_breg, v)
        models[v] = [p3.fit_wide(item, seed, steps=1000) for seed in range(3)]
        print(f'[confirm] Fitted {v}', flush=True)
        del item
    del tr_data, tr_ext, tr_h2, tr_breg

    specs = [
        ('base_wide', 'base_wide', 'base_wide'),
        ('band2_vh', 'band2_vh', 'band2_vh'),
        ('tri_band_vh', 'tri_band_vh', 'tri_band_vh'),
        ('unified', 'unified', 'unified'),
        ('tri_band_swap', 'tri_band_vh', 'tri_band_swap'),
        ('unified_zero', 'unified', 'unified_zero'),
    ]
    results = {name: {} for name, _, _ in specs}
    anchors = {name: {} for name, _, _ in specs}
    for case in CASES:
        te_data, te_ext, te_h2, te_breg = build_dataset(TEST, case, include_bregman=(case != 'yaw'))
        strata = tol.voxel_strata(te_data, TEST) if case == 'bend' else None
        for name, m_key, v_key in specs:
            item = pack_item(te_data, te_ext, te_h2, te_breg, v_key)
            res = p3.eval_model(models[m_key], item, len(TEST), case, anchors[name], strata)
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
            print(f'[confirm] {case:10s} {name:14s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f}{occ_s}{ex}',
                  flush=True)
            del item
        del te_data, te_ext, te_h2, te_breg

    pairs = [('base_wide', name) for name, _, _ in specs[1:]]
    pairs += [('band2_vh', 'tri_band_vh'), ('band2_vh', 'unified'),
              ('tri_band_vh', 'unified'), ('tri_band_swap', 'tri_band_vh'),
              ('unified_zero', 'unified')]
    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after',
                    'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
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
                    w.writerow([case, ref, alt, metric,
                                f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                *[f'{x:.5f}' for x in v['seeds']]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/vertical_basis_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
