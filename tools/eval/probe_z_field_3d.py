"""Track B (Pillar 3 v3): Decoupled 3D sparse ray-visibility & height-semantic Z-Field.

Evaluates on a fresh unseen split (407000..407047 train / 408000..408063 test,
3 seeds, 5 layouts: bend, junction, yaw, transverse, reverse):
  - base:                exact standard 2D Readout (frozen reference)
  - z_geo_decoupled:     strictly frozen base + ZFieldResidualHead(use_sem=False)
  - z_full_decoupled:    strictly frozen base + ZFieldResidualHead(use_sem=True)
  - z_bregman_decoupled: z_full_decoupled + Bregman ground residual (576 params)
  - z_zero:              frozen matched-capacity control zeroing all 3D inputs
  - z_swap:              frozen negative control reversing Z order per pillar
  - vis_flip:            frozen negative control swapping v_front <-> v_shadow
Also measures single-thread CPU latency of sparse_voxel_visibility + ZFieldResidualHead at 200x200x16.
"""
import argparse
import copy
import csv
import importlib
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


p3 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_visibility_height_3d.py'))))
s, r, foot, probe, m, tol = p3.s, p3.r, p3.foot, p3.probe, p3.m, p3.tol
rows = tol.rows
import types
_zf_pkg = types.ModuleType('_zf_probe')
_zf_pkg.__path__ = [str(s.PLUGIN / 'models/model_utils')]
sys.modules[_zf_pkg.__name__] = _zf_pkg
zf = importlib.import_module('_zf_probe.z_field')

TRAIN = range(407000, 407048)
TEST = range(408000, 408064)
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
ROAD, WALK = 11, 13


def _build_z_dataset(ids, case, *, include_bregman=True):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    vgeo_list, vsem_list, breg_list = [], [], []
    zgrid = dict(x=[-28., 28., .4], y=[0., 40., .4], z=[-1.0, 5.4, 6.4])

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
        xyz = r.place_within_cell(points, offsets)  # [1, 1, D, H, W, 3]
        sides = r.surface_sides(depth)
        f = foot.footprint(xyz.flatten(0, 1), depth, assignment, sides, s.GRID, 'conditional', triangle=True)
        live = torch.where(f.index.flatten() >= 0)[0]
        bev_s = f.index.flatten()[live].long()
        pix_s = live % (semantic.size(-2) * semantic.size(-1))
        dr = torch.arange(len(bev_s), dtype=torch.int32)

        def reduce(wt, feat):
            return s.pool(wt, feat.permute(0, 2, 3, 1), dr, pix_s, bev_s,
                          (1, 1, s.NY, s.NX, feat.size(1)), None, None).squeeze(2)

        base = reduce(f.depth.flatten()[live], torch.cat((context, semantic), 1))
        column = (base[:, 2:] + reduce(f.ordered.flatten()[live], semantic * assignment.tilt)).clamp_min(0)
        hit = r.class_surface(column / column.sum(1, True).clamp_min(1.))
        side = r.passage_code(reduce(f.sides.flatten()[live], semantic))
        ob = torch.cat((base[:, :2], hit + side, hit - side), 1)

        # Accumulate exact sparse 3D visibility & semantic field in [1, NX, NY, NZ, C]
        v_geo, v_sem = zf.sparse_voxel_visibility(
            xyz, depth[None], semantic, assignment, zgrid, s.NZ, side_weights=sides[None])
        # Pad XY by 1 to match data.col indexing (x+1)*(NY+2)+(y+1)
        vg_pad = v_geo.new_zeros(s.NX + 2, s.NY + 2, s.NZ, 3)
        vs_pad = v_sem.new_zeros(s.NX + 2, s.NY + 2, s.NZ, 17)
        vg_pad[1:-1, 1:-1] = v_geo[0]
        vs_pad[1:-1, 1:-1] = v_sem[0]
        vgeo_list.append(vg_pad.reshape(-1, s.NZ, 3))
        vsem_list.append(vs_pad.reshape(-1, s.NZ, 17))
        return ob, column

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    # Index directly by (scene_idx, local_col) -> pack [S, (NX+2)*(NY+2), NZ, C]
    vgeo = torch.stack(vgeo_list)   # [S, P, NZ, 3]
    vsem = torch.stack(vsem_list)   # [S, P, NZ, 17]
    breg = torch.cat(breg_list) if breg_list else None
    return data, vgeo, vsem, breg


def _gather_voxel_z(data, vgeo, vsem):
    """Map every target row to its pillar (x, y) and exact z index."""
    stride = (s.NX + 2) * (s.NY + 2)
    scene_i = data.col // stride
    local_c = data.col % stride
    vg_flat = vgeo.reshape(-1, s.NZ, 3)
    vs_flat = vsem.reshape(-1, s.NZ, 17)
    p_idx = scene_i * stride + local_c
    return p_idx, vg_flat, vs_flat


class DecoupledGroundHead(nn.Module):
    """Strict 576-param class-isolated ground residual (road/sidewalk only)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * 9, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('offsets', torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1)
                                                      for j in (-1, 0, 1)]))

    def forward(self, g_feat, col):
        patch = g_feat[col[:, None] + self.offsets].flatten(1)
        return self.net(patch).squeeze(-1)


def _base_column_logits(base_net, data, unique_cols):
    patch = data.features[unique_cols[:, None] + base_net.offsets]
    return base_net.layers(patch.flatten(1)).view(-1, s.NZ, 18)


def fit_z_head(base_net, data, vgeo, vsem, seed, *, use_sem=True, steps=800):
    """Fit ZFieldResidualHead on top of a STRICTLY FROZEN 2D base readout."""
    base_copy = copy.deepcopy(base_net).eval()
    for p in base_copy.parameters():
        p.requires_grad_(False)
    w_before = base_copy.layers[0].weight.detach().clone()

    torch.manual_seed(seed)
    z_head = zf.ZFieldResidualHead(num_classes=18, sem_classes=17, hidden=32, use_sem=use_sem)
    with torch.no_grad():
        uniq, inv = data.col.unique(return_inverse=True)
        stride = (s.NX + 2) * (s.NY + 2)
        base_u = _base_column_logits(base_copy, data, uniq)
        vg_u = vgeo[uniq // stride, uniq % stride]
        vs_u = vsem[uniq // stride, uniq % stride]

    # Sample balanced target rows using exact pillar index `inv`
    params = list(z_head.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        p_sub = inv[idxs]
        pu, pinv = p_sub.unique(return_inverse=True)
        pred_u = z_head(base_u[pu], vg_u[pu], vs_u[pu], s.NZ)
        score = pred_u[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(score, data.target[idxs, 1])
        z_head.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (mu, var) in zip(params, moments):
                mu.lerp_(w.grad, .1)
                var.lerp_(w.grad.square(), .001)
                lr = .004 * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)
    assert torch.equal(base_copy.layers[0].weight, w_before)
    return z_head.eval()


def fit_bregman_ground(base_net, z_head, data, vgeo, vsem, breg, seed, steps=600):
    """Fit 576-param class-isolated ground residual on top of frozen base + Z-Field."""
    torch.manual_seed(seed)
    g_head = DecoupledGroundHead()
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
    ground_rows = torch.where((data.target[:, 1] == ROAD) | (data.target[:, 1] == WALK))[0]
    y_g = (data.target[ground_rows, 1] == WALK).float()
    with torch.no_grad():
        uniq, inv_g = data.col[ground_rows].unique(return_inverse=True)
        stride = (s.NX + 2) * (s.NY + 2)
        base_u = _base_column_logits(base_net, data, uniq)
        pred_u = z_head(base_u, vgeo[uniq // stride, uniq % stride],
                        vsem[uniq // stride, uniq % stride], s.NZ)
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
        with torch.no_grad():
            for w, (mu, var) in zip(params, moments):
                mu.lerp_(w.grad, .1)
                var.lerp_(w.grad.square(), .001)
                lr = .008 * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)
    return g_head.eval()


@torch.no_grad()
def eval_variant(base_models, z_models, g_models, data, vgeo, vsem, breg, n_scenes, case,
                 anchor, strata, *, mode='base'):
    stride = (s.NX + 2) * (s.NY + 2)
    uniq, inv = data.col.unique(return_inverse=True)
    sc_u, lc_u = uniq // stride, uniq % stride
    vg_u = vgeo[sc_u, lc_u].clone()
    vs_u = vsem[sc_u, lc_u].clone()
    if mode == 'z_zero':
        vg_u.zero_()
        vs_u.zero_()
    elif mode == 'z_swap':
        vg_u = vg_u.flip(1)
        vs_u = vs_u.flip(1)
    elif mode == 'vis_flip':
        f_ch = vg_u[..., 1].clone()
        vg_u[..., 1] = vg_u[..., 2]
        vg_u[..., 2] = f_ch
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if (breg is not None and mode == 'z_bregman') else None
    truth = data.target[:, 1]
    preds_list = []
    for k, bnet in enumerate(base_models):
        logits_u = _base_column_logits(bnet, data, uniq)
        if mode != 'base':
            logits_u = z_models[k](logits_u, vg_u, vs_u, s.NZ)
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
        scene_i = data.col // stride
        for label, (valid, ok) in masks.items():
            out[f'{case}_{label}_total'] = torch.bincount(scene_i[valid], minlength=n_scenes).numpy()
            out[f'{case}_{label}_paired'] = np.stack([torch.bincount(scene_i[valid & hit], minlength=n_scenes)
                                                      for hit in ok])
    return out


@torch.no_grad()
def bench_200x200x16():
    """Time sparse_voxel_visibility + ZFieldResidualHead at full nuScenes 200x200x16."""
    b, n, d, h, w, nz = 1, 6, 88, 16, 44, 16
    grid = dict(x=[-40., 40., .4], y=[-40., 40., .4], z=[-1., 5.4, 6.4])
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([70., 70., 5.5]) - torch.tensor([35., 35., 0.5])
    # Realistic sharp depth peak + 5% tail
    depth = torch.full((b, n, d, h, w), 0.05 / d)
    depth[:, :, 25] += 0.65
    depth[:, :, 26] += 0.30
    depth = depth / depth.sum(2, keepdim=True)
    sem = torch.rand(b * n, 17, h, w).softmax(1)
    head = zf.ZFieldResidualHead(18, 17, hidden=32, use_sem=True).eval()
    logits = torch.randn(b, 200, 200, nz, 18)
    for _ in range(3):
        vg, vs = zf.sparse_voxel_visibility(pts, depth, sem, None, grid, nz)
        _ = head.forward_volume(logits, vg, vs)
    ts_v, ts_h = [], []
    for _ in range(10):
        t0 = time.perf_counter_ns()
        vg, vs = zf.sparse_voxel_visibility(pts, depth, sem, None, grid, nz)
        t1 = time.perf_counter_ns()
        _ = head.forward_volume(logits, vg, vs)
        t2 = time.perf_counter_ns()
        ts_v.append((t1 - t0) * 1e-6)
        ts_h.append((t2 - t1) * 1e-6)
    print(f'[TIME 200x200x16] sparse_voxel_vis={np.median(ts_v):.2f}ms  '
          f'z_head={np.median(ts_h):.2f}ms  total={np.median(ts_v)+np.median(ts_h):.2f}ms',
          flush=True)


def run(out_csv):
    tr_data, tr_vg, tr_vs, tr_breg = _build_z_dataset(TRAIN, 'train', include_bregman=True)
    base_models = [s.fit(tr_data, seed, steps=1000) for seed in range(3)]
    print('[z_field] Fitted frozen base 2D readouts', flush=True)
    z_geo_models = [fit_z_head(base_models[k], tr_data, tr_vg, tr_vs, k, use_sem=False, steps=800) for k in range(3)]
    print('[z_field] Fitted z_geo_decoupled heads', flush=True)
    z_full_models = [fit_z_head(base_models[k], tr_data, tr_vg, tr_vs, k, use_sem=True, steps=800) for k in range(3)]
    print('[z_field] Fitted z_full_decoupled heads', flush=True)
    g_models = [fit_bregman_ground(base_models[k], z_full_models[k], tr_data, tr_vg, tr_vs, tr_breg, k, steps=600) for k in range(3)]
    print('[z_field] Fitted z_bregman_decoupled residuals', flush=True)
    del tr_data, tr_vg, tr_vs, tr_breg

    specs = [
        ('base', None, None, 'base'),
        ('z_geo', z_geo_models, None, 'z_geo'),
        ('z_full', z_full_models, None, 'z_full'),
        ('z_bregman', z_full_models, g_models, 'z_bregman'),
        ('z_zero', z_full_models, None, 'z_zero'),
        ('z_swap', z_full_models, None, 'z_swap'),
        ('vis_flip', z_full_models, None, 'vis_flip'),
    ]
    results = {name: {} for name, _, _, _ in specs}
    anchors = {name: {} for name, _, _, _ in specs}
    ckpt_dir = Path('/tmp/priorocc-goal/zfield')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        'base': [m.state_dict() for m in base_models],
        'z_geo': [m.state_dict() for m in z_geo_models],
        'z_full': [m.state_dict() for m in z_full_models],
        'g': [m.state_dict() for m in g_models],
    }, ckpt_dir / 'models.pt')
    for case in CASES:
        te_data, te_vg, te_vs, te_breg = _build_z_dataset(TEST, case, include_bregman=(case != 'yaw'))
        strata = tol.voxel_strata(te_data, TEST) if case == 'bend' else None
        for name, zm, gm, mode in specs:
            if name == 'z_bregman' and te_breg is None:
                continue
            res = eval_variant(base_models, zm, gm, te_data, te_vg, te_vs, te_breg,
                               len(TEST), case, anchors[name], strata, mode=mode)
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
            print(f'[z_field] {case:10s} {name:10s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f} '
                  f'veg={sc["vegetation"].mean():.2f}{occ_s}{ex}', flush=True)
        del te_data, te_vg, te_vs, te_breg

    pairs = [('base', 'z_geo'), ('base', 'z_full'), ('base', 'z_bregman'),
             ('z_geo', 'z_full'), ('z_full', 'z_bregman'),
             ('z_zero', 'z_full'), ('z_swap', 'z_full'), ('vis_flip', 'z_full')]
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
    bench_200x200x16()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/z_field_3d_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
