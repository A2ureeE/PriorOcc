"""Stage 3 (/goal): Controlled 3-Seed Simulation Benchmark for PriorOcc-v7 (Decoupled Geo-Sem).

Tests `PriorOccV7DecoupledNet` (`< 106k` params, single-pass, ZERO GeoProbe, ZERO DualBN,
EXACT `z_free` semantic immunity `diff == 0.0`!) with simulator `ob36` semantic features routed
cleanly through `extra_sem` (`34`-ch) so the comparison with `bev2d_fpn`, `v4_moe`, `v33_orig`,
and `v5_hi_sp` is 100% fair!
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

_pkg = types.ModuleType('_v7_sim')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv6 = importlib.import_module('_v7_sim.priorocc_v6')
pv7 = importlib.import_module('_v7_sim.priorocc_v7')

v5 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v5_jca.py'))))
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
_zn_batched = v5._zn_batched
probe = v5.probe
s = v5.s
TRAIN, TEST = v5.TRAIN, v5.TEST
NY, NX, NZ = v5.NY, v5.NX, v5.NZ
Z0, Z1 = v5.Z0, v5.Z1


def _pack_sim_71(l_grid):
    """Convert `[B, 4, 39, Y, X]` into compact `71`-ch `[phys_20, gnd_m(17), elev_m(17), elev_p(17)]`."""
    b, k, _, ny, nx = l_grid.shape
    phys = l_grid[:, :, :5].reshape(b, k * 5, ny, nx)
    gnd_m = l_grid[:, 0, 5:22].clamp_min(0.0)
    elev_m = l_grid[:, 1:, 5:22].clamp_min(0.0).mean(dim=1)
    elev_p = l_grid[:, 1:, 22:39].clamp_min(0.0).amax(dim=1)
    return torch.cat((phys, gnd_m, elev_m, elev_p), dim=1)


def _sim_extra_sem(f_grid, l_grid):
    """Contrast-normalized 2D semantic features (`68`-ch) routed strictly into the semantic branch."""
    b = f_grid.shape[0]
    s_2d = f_grid[:, 2:]
    w_pil = l_grid[:, :, 0].sum(dim=1, keepdim=True)
    w_sc = 0.25 + 0.75 * (w_pil / (w_pil + 0.08))
    t_st = torch.cat((s_2d[:, :17], s_2d[:, 17:34]), dim=0)
    w_st = torch.cat((w_sc, w_sc), dim=0)
    e_st = w_sc.new_full((2 * b, 1, 1, 1), 0.12)
    cn1, cn2 = _zn_batched(t_st, w_st, e_st).chunk(2, dim=0)
    return torch.cat((s_2d, cn1, cn2), dim=1)


class SimV7Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.vbasis = pv6.LearnableVerticalBasis(k_layers=4, nz=NZ, z_range=(Z0, Z1))
        self.net = pv7.PriorOccV7DecoupledNet(
            vis_dim=2, k_layers=4, c=32, out_c_geo=24, out_c_sem=40,
            nz=NZ, num_classes=18, use_sem_prior=True, use_bayesian_rev=True,
            use_hi_detail=True, use_sparse_taylor=True, active_thresh=0.01,
            vbasis=self.vbasis, z_range=(Z0, Z1), extra_sem_dim=68,
        )

    def forward_train_loss(self, fb, lb, u_sl, u_yp, u_xp, inv, z_b, y_b, aug_rng):
        cmp71 = _pack_sim_71(lb)
        ex = _sim_extra_sem(fb, lb)
        logits, aux = self.net(fb[:, :2], cmp71, extra_sem=ex, return_aux=True)
        loss_occ = F.cross_entropy(logits[u_sl, u_xp, u_yp][inv, z_b], y_b)
        # Direct 1/2x visual-geo pillar semantic supervision (100% immune to q_2d!)
        hy, hx = aux['p_vg_log'].shape[-2:]
        occ_m = y_b < 17
        if bool(occ_m.any().item()):
            iy_h = (u_yp[inv[occ_m]] // 2).clamp(0, hy - 1)
            ix_h = (u_xp[inv[occ_m]] // 2).clamp(0, hx - 1)
            pv_s = aux['p_vg_log'].permute(0, 2, 3, 1)[u_sl[inv[occ_m]], iy_h, ix_h]
            loss_pvg = 0.25 * F.cross_entropy(pv_s, y_b[occ_m])
        else:
            loss_pvg = loss_occ * 0.0

        # Unified 1/2x global + local reliability supervision (zero extra backbone!)
        sem_m = lb[:, :, 5:22].clamp_min(0.0)
        sem_corr, is_glob, loc_t = v5._corrupt_3regime_train(sem_m, y_b, u_sl[inv], u_yp[inv], u_xp[inv], aug_rng)
        sm_c_pil = 0.5 * (sem_corr[:, 0] + sem_corr[:, 1:].mean(dim=1))
        sm_c_h = F.avg_pool2d(sm_c_pil, 2, ceil_mode=True)
        rs_x, rl_x, _ = self.net._compute_agree_half(aux['pv_h'], sm_c_h, aux['w_pil_h'])
        t_sc = torch.where(is_glob > 0.5, torch.zeros_like(rs_x), torch.full_like(rs_x, 0.95))
        l_sc = 0.5 * (F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], 0.95))
                      + pv6._balanced_bce(rs_x, t_sc, torch.ones_like(rs_x, dtype=torch.bool)))
        act_h = aux['w_pil_h'] > 0.05
        loc_t_h = F.avg_pool2d(loc_t, 2, ceil_mode=True)
        l_lc = 0.5 * (pv6._balanced_bce(aux['r_loc_logit'], torch.full_like(aux['r_loc_logit'], 0.95), act_h)
                      + pv6._balanced_bce(rl_x, loc_t_h, act_h))
        return loss_occ + loss_pvg + 0.35 * (l_sc + l_lc)

    def encode(self, fb, lb, mode=None):
        cmp71 = _pack_sim_71(lb)
        ex = _sim_extra_sem(fb, lb)
        return (self.net(fb[:, :2], cmp71, extra_sem=ex, return_aux=False),)

    def decode(self, enc, lb, si, yp, xp):
        return enc[0][si, xp, yp]


def fit_v7(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps, device='cuda'):
    if not isinstance(net, SimV7Adapter):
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
def predict_v7(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cuda'):
    if not isinstance(net, SimV7Adapter):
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
    print(f'[v7-sim] device={device} steps={args.steps}', flush=True)

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(TRAIN, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(TRAIN))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    configs = [
        ('bev2d_fpn',   lambda: BEV2DBaseline(c=36, out_c=72)),
        ('v4_moe',      lambda: PriorOccV4Net()),
        ('v33_orig',    lambda: PriorOccUniNetV2()),
        ('v5_hi_sp',    lambda: PriorOccUniNetJCA(use_local_gate=False, use_diag_stem=False, use_hi_detail=True, use_sparse_taylor=True)),
        ('v7_decoupled', lambda: SimV7Adapter()),
    ]
    trained = {}
    for name, fn in configs:
        tm = time.perf_counter()
        trained[name] = []
        for sd in (0, 1, 2):
            torch.manual_seed(sd)
            trained[name].append(fit_v7(fn(), f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, args.steps, device=device))
        print(f'[v7-sim] Fitted {name:13s} (3s) params={_nparams(trained[name][0]):7,} in {time.perf_counter()-tm:.1f}s', flush=True)

    bench_specs = [(n, trained[n][0], ('moe' if n in ('v33_orig', 'v5_hi_sp') else None)) for n, _ in configs]
    v5.bench_200_realistic(bench_specs, active_frac=0.35, device=device, tag='40k-sp35')
    v5.bench_200_realistic(bench_specs, active_frac=1.00, device=device, tag='40k-dense')
    for n, _ in configs:
        trained[n][0].to(device)

    rows, ci_rows = [], []
    def _eval(te_d, f_te, l_te, si_te, yp_te, xp_te, case, qm):
        h_map = {}
        for n, _ in configs:
            preds = [predict_v7(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0], device=device)[0] for net in trained[n]]
            h = np.stack([probe.g.histograms(te_d, y, len(TEST)) for y in preds])
            sc = s.metrics(h.sum(1))
            h_map[n] = h
            print(
                f'[v7] {case:10s} {qm:16s} {n:13s} mIoU={sc["miou"].mean():.3f} Geo={sc["geometry"].mean():.2f} '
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
            dm, lo, hi, dg, glo, ghi, cp, cn = _paired_ci(h_map['v7_decoupled'], h_map[ref], n_boot=1000, seed=0)
            print(f'[v7-CI] {case:10s} {qm:16s} v7 vs {ref:10s} dmIoU={dm:+.3f} [{lo:+.3f},{hi:+.3f}] CI+={cp}/9 CI-={cn}/9', flush=True)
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
    print(f'[v7-sim] Saved -> {args.csv} & {args.ci_csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v7_sim_3seed.csv'))
    ap.add_argument('--ci-csv', type=Path, default=Path('experiment_reports/priorocc_v7_sim_ci.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
