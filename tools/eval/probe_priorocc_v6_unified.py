"""Stage 2 (/goal): Controlled 3-Seed Simulation Confirmation for PriorOcc-v6 (Single-Pass Bayesian).

Directly compares ONE single-pass unified `PriorOccV6UnifiedNet` (NO GeoProbe, NO DualBN, NO 2-pass!)
against `bev2d_fpn`, `v4_moe`, `v33_orig`, and `v5_hi_sp` across:
  - 3 seeds x 5 clean layouts (`bend`, `junction`, `yaw`, `transverse`, `reverse`)
  - 3 realistic local semantic error stress tests (`local_ped_miss`, `local_moto_misid`, `local_walk_bleed`)
  - 4 global degradations (`pos_jitter`, `class_confuse`, `sem_wrong`, `sem_off`)
  - Realistic `40k-sp35` (35% active) & worst-case `40k-dense` (100% active) `200x200x16` CUDA/VRAM benchmarks
"""
import argparse
import csv
import importlib
import math
from pathlib import Path
import runpy
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_pkg = types.ModuleType('_v6_sim')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv6 = importlib.import_module('_v6_sim.priorocc_v6')

v5 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v5_jca.py'))))
v33 = v5.v33
build_dataset_v22 = v5.build_dataset_v22
build_local_degraded = v5.build_local_degraded
BEV2DBaseline = v5.BEV2DBaseline
PriorOccV4Net = v5.PriorOccV4Net
PriorOccUniNetV2 = v5.PriorOccUniNetV2
PriorOccUniNetJCA = v5.PriorOccUniNetJCA
_build_pools = v5._build_pools
_sample_batch = v5._sample_batch
_nparams = v5._nparams
_adamw_step_fast = v5._adamw_step_fast
_paired_ci = v5._paired_ci
probe = v5.probe
s = v5.s
TRAIN, TEST = v5.TRAIN, v5.TEST
NY, NX, NZ = v5.NY, v5.NX, v5.NZ
Z0, Z1 = v5.Z0, v5.Z1


class SimV6Adapter(nn.Module):
    """Exact same `PriorOccV6UnifiedNet` adapted to simulator's `(f_grid [B,36,Y,X], l_grid [B,4,39,Y,X])`."""

    def __init__(self):
        super().__init__()
        self.vbasis = pv6.LearnableVerticalBasis(k_layers=4, nz=NZ, z_range=(Z0, Z1))
        # In the simulator `f_grid[:, :2]` holds pure visual/geometry channels (no 2D semantic leakage!)
        self.net = pv6.PriorOccV6UnifiedNet(
            vis_dim=2, k_layers=4, c=32, out_c=64, nz=NZ, num_classes=18,
            use_sem_prior=True, use_bayesian_rev=True, use_hi_detail=True,
            use_sparse_taylor=True, active_thresh=0.01, vbasis=self.vbasis, z_range=(Z0, Z1),
        )

    def forward_train_loss(self, fb, lb, u_sl, u_yp, u_xp, inv, z_b, y_b, aug_rng):
        b, k, _, ny, nx = lb.shape
        # Exact single-pass forward through the shared visual-geo-vis trunk!
        logits, aux = self.net(fb[:, :2], lb.view(b, k * 39, ny, nx), return_aux=True)
        # Index voxels [M, 18]
        v_pred = logits[u_sl, u_xp, u_yp][inv, z_b]
        loss_occ = F.cross_entropy(v_pred, y_b)

        # Direct Occ3D supervision for p_vg (100% semantic-prior-free!)
        k_of_z = aux['phi'].detach().argmax(dim=-1)
        k_s = k_of_z.index_select(0, z_b)
        p_vg_p = aux['p_vg_log'].permute(0, 4, 3, 1, 2)
        loss_pvg = F.cross_entropy(p_vg_p[u_sl, u_xp, u_yp][inv, k_s], y_b.clamp(0, 16))
        # Filter to occupied classes < 17
        occ_m = y_b < 17
        loss_pvg = F.cross_entropy(p_vg_p[u_sl, u_xp, u_yp][inv, k_s][occ_m], y_b[occ_m]) if bool(occ_m.any().item()) else loss_occ * 0.0

        # Unified global + local Bayesian reliability supervision (zero extra backbone!)
        sem_m = lb[:, :, 5:22].clamp_min(0.0)
        pv_pil = F.softmax(aux['p_vg_log'].detach(), dim=2).mean(dim=1)
        w_pil = aux['w_pil']

        def _agree_logits(sm):
            sm_p = sm.sum(dim=1)
            sm_mass = sm_p.sum(dim=1, keepdim=True)
            qp = sm_p / sm_mass.clamp_min(1e-4)
            mr = (sm_mass / (w_pil + 0.05)).clamp(0.0, 2.0)
            ent = -(qp * qp.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(17.0)
            cos_vq = self.net._safe_cos(pv_pil, qp, dim=1)
            l1_vq = (pv_pil - qp).abs().sum(dim=1, keepdim=True)
            ag = torch.cat((mr, ent, cos_vq, l1_vq), dim=1)
            rl = self.net.r_loc(ag)
            ag_sc = (ag * w_pil).sum(dim=(2, 3)) / w_pil.sum(dim=(2, 3)).clamp_min(1e-4)
            rs = self.net.r_scene(ag_sc)
            return rs, rl

        sem_corr, is_glob, loc_t = v5._corrupt_3regime_train(sem_m, y_b, u_sl[inv], u_yp[inv], u_xp[inv], aug_rng)
        rs_x, rl_x = _agree_logits(sem_corr)
        t_sc = torch.where(is_glob > 0.5, torch.zeros_like(rs_x), torch.full_like(rs_x, 0.95))
        l_sc_c = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], 0.95))
        l_sc_x = pv6._balanced_bce(rs_x, t_sc, torch.ones_like(rs_x, dtype=torch.bool))
        act_m = w_pil > 0.05
        l_lc_c = pv6._balanced_bce(aux['r_loc_logit'], torch.full_like(aux['r_loc_logit'], 0.95), act_m)
        l_lc_x = pv6._balanced_bce(rl_x, loc_t, act_m)
        loss_rel = 0.25 * (l_sc_c + l_sc_x + l_lc_c + l_lc_x)
        return loss_occ + 0.30 * loss_pvg + loss_rel

    def encode(self, fb, lb, mode=None):
        b, k, _, ny, nx = lb.shape
        return (self.net(fb[:, :2], lb.view(b, k * 39, ny, nx), return_aux=False),)

    def decode(self, enc, lb, si, yp, xp):
        return enc[0][si, xp, yp]


def fit_v6(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps, device='cuda'):
    if not isinstance(net, SimV6Adapter):
        return v5.fit_net_v5(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps, device=device)
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    net = net.to(device).train()
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    for step in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        sc_ids = torch.randperm(n_sc, generator=sample_rng)[:min(4, n_sc)].tolist()
        lmap = {sc: li for li, sc in enumerate(sc_ids)}
        v_idx = _sample_batch(pools, sc_ids, 2048, cw, sample_rng)
        sl_cpu = torch.tensor([lmap[int(x)] for x in si.index_select(0, v_idx).tolist()], dtype=torch.long)
        yb_cpu = y_cls.index_select(0, v_idx)
        zb_cpu = z_idx.index_select(0, v_idx)
        yp_cpu = yp.index_select(0, v_idx)
        xp_cpu = xp.index_select(0, v_idx)
        pkey = (sl_cpu * NY + yp_cpu) * NX + xp_cpu
        ukey, inv_cpu = pkey.unique(return_inverse=True)
        u_sl = torch.div(ukey, NY * NX, rounding_mode='floor').to(device)
        u_rem = ukey - u_sl.cpu() * (NY * NX)
        u_yp = torch.div(u_rem, NX, rounding_mode='floor').to(device)
        u_xp = (u_rem - u_yp.cpu() * NX).to(device)
        loss = net.forward_train_loss(
            f_grid[sc_ids].to(device), l_grid[sc_ids].to(device),
            u_sl, u_yp, u_xp, inv_cpu.to(device), zb_cpu.to(device), yb_cpu.to(device), aug_rng,
        )
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v6(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cuda'):
    if not isinstance(net, SimV6Adapter):
        return v5.predict_v5(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=chunk_sc, device=device)
    preds = torch.empty(len(si), dtype=torch.long)
    for st in range(0, f_grid.shape[0], chunk_sc):
        en = min(f_grid.shape[0], st + chunk_sc)
        idx = ((si >= st) & (si < en)).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        sl = (si.index_select(0, idx) - st).to(device)
        ypl = yp.index_select(0, idx).to(device)
        xpl = xp.index_select(0, idx).to(device)
        zl = z_idx.index_select(0, idx).to(device)
        logits = net.encode(f_grid[st:en].to(device), l_grid[st:en].to(device))[0]
        preds.index_copy_(0, idx, logits[sl, xpl, ypl, zl].argmax(dim=-1).cpu())
    return preds, float('nan')


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[v6-sim] device={device} steps={args.steps}', flush=True)

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(TRAIN, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(TRAIN))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    configs = [
        ('bev2d_fpn',   lambda: BEV2DBaseline(c=36, out_c=72)),
        ('v4_moe',      lambda: PriorOccV4Net()),
        ('v33_orig',    lambda: PriorOccUniNetV2()),
        ('v5_hi_sp',    lambda: PriorOccUniNetJCA(use_local_gate=False, use_diag_stem=False, use_hi_detail=True, use_sparse_taylor=True)),
        ('v6_unified',  lambda: SimV6Adapter()),
    ]
    trained = {}
    for name, fn in configs:
        tm = time.perf_counter()
        trained[name] = []
        for sd in (0, 1, 2):
            torch.manual_seed(sd)
            trained[name].append(fit_v6(fn(), f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, args.steps, device=device))
        print(f'[v6-sim] Fitted {name:12s} (3s) params={_nparams(trained[name][0]):7,} in {time.perf_counter()-tm:.1f}s', flush=True)

    bench_specs = [(n, trained[n][0], ('moe' if n in ('v33_orig', 'v5_hi_sp') else None)) for n, _ in configs]
    v5.bench_200_realistic(bench_specs, active_frac=0.35, device=device, tag='40k-sp35')
    v5.bench_200_realistic(bench_specs, active_frac=1.00, device=device, tag='40k-dense')
    for n, _ in configs:
        trained[n][0].to(device)

    rows, ci_rows = [], []
    def _eval(te_d, f_te, l_te, si_te, yp_te, xp_te, case, qm):
        h_map = {}
        for n, _ in configs:
            preds = [predict_v6(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0], device=device)[0] for net in trained[n]]
            h = np.stack([probe.g.histograms(te_d, y, len(TEST)) for y in preds])
            sc = s.metrics(h.sum(1))
            h_map[n] = h
            print(
                f'[v6] {case:10s} {qm:16s} {n:11s} mIoU={sc["miou"].mean():.3f} Geo={sc["geometry"].mean():.2f} '
                f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} trk={sc["truck"].mean():.2f}',
                flush=True,
            )
            rows.append([case, qm, n, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                         f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                         f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                         f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                         f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}'])
        for ref in ('bev2d_fpn', 'v4_moe', 'v33_orig', 'v5_hi_sp'):
            dm, lo, hi, dg, glo, ghi, cp, cn = _paired_ci(h_map['v6_unified'], h_map[ref], n_boot=1000, seed=0)
            print(f'[v6-CI] {case:10s} {qm:16s} v6 vs {ref:10s} dmIoU={dm:+.3f} [{lo:+.3f},{hi:+.3f}] CI+={cp}/9 CI-={cn}/9', flush=True)
            ci_rows.append([case, qm, ref, f'{dm:+.3f}', f'{lo:+.3f}', f'{hi:+.3f}', f'{dg:+.2f}', f'{cp}/9', f'{cn}/9'])

    for case in ('bend', 'junction', 'yaw', 'transverse', 'reverse'):
        _eval(*build_dataset_v22(TEST, case, k_layers=4, q_mode='clean'), case, 'clean')
    for qm in ('local_ped_miss', 'local_moto_misid', 'local_walk_bleed'):
        _eval(*build_local_degraded('bend', qm), 'bend', qm)
    for qm in ('pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off'):
        _eval(*build_dataset_v22(TEST, 'bend', k_layers=4, q_mode=qm), 'bend', qm)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                    'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation'])
        w.writerows(rows)
    args.ci_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.ci_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'q_mode', 'ref', 'd_miou', 'miou_lo', 'miou_hi', 'd_geo', 'ci_pos', 'ci_neg'])
        w.writerows(ci_rows)
    print(f'[v6-sim] Saved -> {args.csv} & {args.ci_csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v6_confirm_3seed.csv'))
    ap.add_argument('--ci-csv', type=Path, default=Path('experiment_reports/priorocc_v6_ci_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
