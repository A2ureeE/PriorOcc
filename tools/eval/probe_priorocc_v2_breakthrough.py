"""PriorOcc-v2.1 Breakthrough Study: Grouped K=4 + Mean/PeakExcess + Continuous-Z Taylor + PriorDrop.

Directly tests the 3 exact root-cause fixes diagnosed from Phase 1 (`priorocc_v2_summary.csv`):
  1. Grouped per-layer 3x3 spatial convs (`groups=K=4`, c=24 -> ~108.6k params, strictly <= 116,280):
     each height band gets its own dedicated spatial kernel (ground vs VRU vs tall canopy).
  2. Separated Mean + non-negative Peak-Excess 2D Prior Anchor (`log1p(4*sem_m)*g_m + log1p(4*peak_ex)*g_p`),
     fixing the boundary-noise amplification caused by replacing sem_m with sem_p.
  3. Algebraic Continuous-Z Taylor Readout (single primary Occ decoder, ZERO flat 288-ch head,
     ZERO RayHead/GroundHead/occ_head+delta double prediction):
       L(z_m) = sum_k phi_k(z_m) * (L_base_k + (z_hat_m - z_mean_k) * L_slope_k) + z_bias
  4. Training-time `PriorDrop` (20% scenes, isolated `aug_rng`) so the visual-semantic agreement
     gate `g_agree` genuinely learns to detect and suppress wrong/confused SegFormer priors!
  5. Fair input-matched pure-2D control `bev2d_fpn_plus` receiving the EXACT SAME `36 + 4*39 = 192`
     lifted channels collapsed into 2D!
"""
import argparse
import csv
import math
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


v2 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v2.py'))))
build_layered_dataset = v2.build_layered_dataset
_make_phi_k = v2._make_phi_k
_build_pools = v2._build_pools
_sample_batch = v2._sample_batch
_adamw_step = v2._adamw_step
_nparams = v2._nparams
BEV2DBaseline = v2.BEV2DBaseline
TRAIN, TEST = v2.TRAIN, v2.TEST
NY, NX, NZ = v2.NY, v2.NX, v2.NZ
Z0, Z1 = v2.Z0, v2.Z1
s, probe = v2.s, v2.probe


class BEV2DBaselinePlus(nn.Module):
    """Input-matched height-collapsed pure-2D FPN receiving identical f_grid + flattened l_grid."""
    def __init__(self, k_layers=4, c=34, out_c=70, nz=NZ, num_classes=18):
        super().__init__()
        self.k_layers = k_layers
        self.nz = nz
        self.num_classes = num_classes
        in_ch = 36 + k_layers * 39
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 1, bias=False),
            nn.BatchNorm2d(c, momentum=0.05),
            nn.SiLU(),
        )
        def blk():
            return nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU(),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05),
            )
        self.b1, self.b2, self.b3 = blk(), blk(), blk()
        self.fuse = nn.Sequential(
            nn.Conv2d(c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c, momentum=0.05),
            nn.SiLU(),
        )
        self.head = nn.Linear(out_c, nz * num_classes)

    def encode(self, f_grid, l_grid):
        b, k, ch, ny, nx = l_grid.shape
        inp = torch.cat((f_grid, l_grid.reshape(b, k * ch, ny, nx)), dim=1)
        p1 = F.silu((h := self.stem(inp)) + self.b1(h))
        p2_in = F.avg_pool2d(p1, 2, ceil_mode=True)
        p2 = F.silu(p2_in + self.b2(p2_in))
        p3_in = F.avg_pool2d(p2, 2, ceil_mode=True)
        p3 = F.silu(p3_in + self.b3(p3_in))
        u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + F.interpolate(u2, size=p1.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(u1)

    def decode(self, enc, _l_grid, si, yp, xp, return_gate=False):
        out = self.head(enc[si, :, yp, xp]).view(-1, self.nz, self.num_classes)
        return (out, None) if return_gate else out


class GroupedLayerBlock(nn.Module):
    """Per-layer dedicated spatial & channel convs (groups=K) + zero-init vertical LayerMix."""
    def __init__(self, k_layers, c):
        super().__init__()
        self.k_layers = k_layers
        self.c = c
        kc = k_layers * c
        self.conv_sp = nn.Conv2d(kc, kc, 3, padding=1, groups=k_layers, bias=False)
        self.bn_sp = nn.BatchNorm2d(kc, momentum=0.05)
        self.conv_ch = nn.Conv2d(kc, kc, 1, groups=k_layers, bias=False)
        self.bn_ch = nn.BatchNorm2d(kc, momentum=0.05)
        self.layer_mix = nn.Parameter(torch.zeros(k_layers, k_layers, c))

    def forward(self, x_k):
        b, k, c, h, w = x_k.shape
        x_flat = x_k.reshape(b, k * c, h, w)
        hs = F.silu(self.bn_sp(self.conv_sp(x_flat)))
        hc = self.bn_ch(self.conv_ch(hs)).reshape(b, k, c, h, w)
        hs_k = hs.reshape(b, k, c, h, w)
        mixed = torch.einsum('ijc,bjchw->bichw', self.layer_mix, hs_k)
        return F.silu(x_k + hc + mixed)


class PriorOccV21Net(nn.Module):
    """Single Unified Network + Single Primary Occ Decoder (Taylor Continuous-Z or Flat)."""
    def __init__(self, k_layers=4, c=24, nz=NZ, num_classes=18, readout='taylor'):
        super().__init__()
        assert readout in ('taylor', 'flat')
        self.k_layers = k_layers
        self.c = c
        self.nz = nz
        self.num_classes = num_classes
        self.readout = readout
        kc = k_layers * c

        self.register_buffer('phi', _make_phi_k(k_layers, nz=nz), persistent=False)
        dz = (Z1 - Z0) / nz
        z_hat = torch.tensor([((Z0 + (i + 0.5) * dz) - Z0) / (Z1 - Z0) for i in range(nz)],
                             dtype=torch.float32).clamp(0., 1.)
        self.register_buffer('z_hat', z_hat, persistent=False)

        self.stem_ob = nn.Conv2d(36, kc, 1, bias=False)
        self.stem_k = nn.Conv2d(k_layers * 39, kc, 1, groups=k_layers, bias=False)
        self.layer_emb = nn.Parameter(torch.zeros(1, k_layers, c, 1, 1))
        self.stem_bn = nn.BatchNorm2d(kc, momentum=0.05)

        self.enc1 = GroupedLayerBlock(k_layers, c)
        self.enc2 = GroupedLayerBlock(k_layers, c)
        self.enc3 = GroupedLayerBlock(k_layers, c)
        self.fuse = GroupedLayerBlock(k_layers, c)

        self.vis_g2 = nn.Conv2d(k_layers * 5, kc, 1, groups=k_layers, bias=True)
        self.vis_g1 = nn.Conv2d(k_layers * 5, kc, 1, groups=k_layers, bias=True)
        nn.init.zeros_(self.vis_g2.weight); nn.init.zeros_(self.vis_g2.bias)
        nn.init.zeros_(self.vis_g1.weight); nn.init.zeros_(self.vis_g1.bias)
        self.sharp_skip = nn.Conv2d(kc, kc, 1, groups=k_layers, bias=False)

        if readout == 'taylor':
            self.base_head = nn.Linear(c + 5, num_classes)
            self.slope_head = nn.Linear(c + 5, num_classes)
            nn.init.zeros_(self.slope_head.weight)
            nn.init.zeros_(self.slope_head.bias)
            self.z_bias = nn.Parameter(torch.zeros(nz, num_classes))
        else:
            self.flat_head = nn.Linear(kc, nz * num_classes)

        # Separated Mean + non-negative Peak-Excess 2D Prior Anchor
        self.prior_gain_m = nn.Parameter(torch.full((17,), 0.5))
        self.prior_gain_p = nn.Parameter(torch.full((17,), 0.1))
        # Visual-semantic agreement gate (detects & suppresses wrong/confused 2D priors)
        self.agree_gate = nn.Sequential(
            nn.Linear(c + 5 + 17 + 17, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.agree_gate[-1].weight)
        nn.init.constant_(self.agree_gate[-1].bias, 1.0)

    def _pool(self, x_k):
        b, k, c, h, w = x_k.shape
        return F.avg_pool2d(x_k.reshape(b * k, c, h, w), 2, ceil_mode=True).reshape(
            b, k, c, (h + 1) // 2, (w + 1) // 2)

    def _up(self, hi, hw):
        b, k, c, _, _ = hi.shape
        return F.interpolate(hi.reshape(b * k, c, hi.shape[-2], hi.shape[-1]),
                             size=hw, mode='bilinear', align_corners=False).reshape(b, k, c, hw[0], hw[1])

    def encode(self, f_grid, l_grid):
        b, k, _, ny, nx = l_grid.shape
        kc = k * self.c
        phys = l_grid[:, :, :5]
        h_ob = self.stem_ob(f_grid).reshape(b, k, self.c, ny, nx)
        h_k = self.stem_k(l_grid.reshape(b, k * 39, ny, nx)).reshape(b, k, self.c, ny, nx)
        h = h_ob + h_k + self.layer_emb
        x = F.silu(self.stem_bn(h.reshape(b, kc, ny, nx))).reshape(b, k, self.c, ny, nx)
        p1 = self.enc1(x)
        p2 = self.enc2(self._pool(p1))
        p3 = self.enc3(self._pool(p2))
        pv1 = phys.reshape(b, k * 5, ny, nx)
        pv2 = F.avg_pool2d(pv1, 2, ceil_mode=True)
        g2 = torch.sigmoid(self.vis_g2(pv2)).reshape(b, k, self.c, p2.shape[-2], p2.shape[-1])
        u2 = p2 + g2 * self._up(p3, p2.shape[-2:])
        g1 = torch.sigmoid(self.vis_g1(pv1)).reshape(b, k, self.c, ny, nx)
        u1 = p1 + g1 * self._up(u2, (ny, nx))
        fused = self.fuse(u1)
        skip = self.sharp_skip(x.reshape(b, kc, ny, nx)).reshape(b, k, self.c, ny, nx)
        return fused + skip  # [B, K, c, Y, X]

    def decode(self, enc, l_grid, si, yp, xp, return_gate=False):
        hp = enc[si, :, :, yp, xp]            # [M, K, c]
        phys_p = l_grid[si, :, :5, yp, xp]    # [M, K, 5]
        sem_m = l_grid[si, :, 5:22, yp, xp].clamp_min(0.)
        sem_p = l_grid[si, :, 22:39, yp, xp].clamp_min(0.)
        peak_ex = (sem_p - sem_m).clamp_min(0.)

        if self.readout == 'taylor':
            feat = torch.cat((hp, phys_p), dim=-1)  # [M, K, c+5]
            l_base = self.base_head(feat)           # [M, K, C]
            l_slope = self.slope_head(feat)         # [M, K, C]
            z_mean_k = phys_p[..., 1]               # [M, K]
            dz = (self.z_hat[None, :, None] - z_mean_k[:, None, :]).clamp(-0.5, 0.5)  # [M, Z, K]
            w0 = self.phi[None, :, :]               # [1, Z, K]
            w1 = w0 * dz                            # [M, Z, K]
            logits = (torch.einsum('zk,bkc->bzc', self.phi, l_base)
                      + torch.einsum('bzk,bkc->bzc', w1, l_slope)
                      + self.z_bias[None, :, :])
        else:
            logits = self.flat_head(hp.reshape(hp.shape[0], -1)).view(-1, self.nz, self.num_classes)

        anchor_k = (torch.log1p(4.0 * sem_m) * self.prior_gain_m.view(1, 1, 17)
                    + torch.log1p(4.0 * peak_ex) * self.prior_gain_p.view(1, 1, 17))
        g_a = torch.sigmoid(self.agree_gate(torch.cat((hp, phys_p, sem_m, peak_ex), dim=-1)))  # [M, K, 1]
        sem_z = torch.einsum('zk,mkc->mzc', self.phi, anchor_k * g_a)
        out = logits.clone()
        out[..., :17] = out[..., :17] + sem_z
        return (out, g_a) if return_gate else out


def _apply_prior_drop(f_b, l_b, aug_rng, p_drop=0.20):
    """Perturb ONLY 2D semantic channels on `p_drop` fraction of batch scenes.

    Leaves visual channels `f_b[:, :2]` and physical/geometry moments `l_b[:, :, :5]` intact.
    Uses a strictly isolated `aug_rng` so `sample_rng` draws identical batches across models.
    """
    b = f_b.shape[0]
    f_out = f_b.clone()
    l_out = l_b.clone()
    for bi in range(b):
        if float(torch.rand((), generator=aug_rng).item()) >= p_drop:
            continue
        mode = float(torch.rand((), generator=aug_rng).item())
        if mode < 0.50:
            # Class confusion / permutation: mix 0.3 clean + 0.7 rolled class channels
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            f_out[bi, 2:19] = 0.3 * f_out[bi, 2:19] + 0.7 * torch.roll(f_out[bi, 2:19], shift, dims=0)
            f_out[bi, 19:36] = 0.3 * f_out[bi, 19:36] + 0.7 * torch.roll(f_out[bi, 19:36], shift, dims=0)
            l_out[bi, :, 5:22] = 0.3 * l_out[bi, :, 5:22] + 0.7 * torch.roll(l_out[bi, :, 5:22], shift, dims=1)
            l_out[bi, :, 22:39] = 0.3 * l_out[bi, :, 22:39] + 0.7 * torch.roll(l_out[bi, :, 22:39], shift, dims=1)
        elif mode < 0.75:
            # Semantic dropout (sem_off)
            f_out[bi, 2:].zero_()
            l_out[bi, :, 5:].zero_()
        else:
            # Random spatial jitter +-1..2 cells
            dy = int(torch.choice(torch.tensor([-2, -1, 1, 2]), generator=aug_rng)) if hasattr(torch, 'choice') else (
                [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())])
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            f_out[bi, 2:] = torch.roll(f_out[bi, 2:], shifts=(dy, dx), dims=(-2, -1))
            l_out[bi, :, 5:] = torch.roll(l_out[bi, :, 5:], shifts=(dy, dx), dims=(-2, -1))
    return f_out, l_out


def fit_net_v21(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
                batch_sc=4, n_vox=2048, p_drop=0.0):
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    net.train()
    for step in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        sc_ids = torch.randperm(n_sc, generator=sample_rng)[:min(batch_sc, n_sc)].tolist()
        lmap = {sc: li for li, sc in enumerate(sc_ids)}
        v_idx = _sample_batch(pools, sc_ids, n_vox, cw, sample_rng)
        s_loc = torch.tensor([lmap[int(x)] for x in si.index_select(0, v_idx).tolist()], dtype=torch.long)
        y_b = y_cls.index_select(0, v_idx)
        z_b = z_idx.index_select(0, v_idx)
        yp_b = yp.index_select(0, v_idx)
        xp_b = xp.index_select(0, v_idx)
        pkey = (s_loc * NY + yp_b) * NX + xp_b
        ukey, inv = pkey.unique(return_inverse=True)
        u_sl = torch.div(ukey, NY * NX, rounding_mode='floor')
        u_rem = ukey - u_sl * (NY * NX)
        u_yp = torch.div(u_rem, NX, rounding_mode='floor')
        u_xp = u_rem - u_yp * NX

        fb = f_grid[sc_ids]
        lb = l_grid[sc_ids]
        if p_drop > 0.0:
            fb, lb = _apply_prior_drop(fb, lb, aug_rng, p_drop=p_drop)
        enc = net.encode(fb, lb)
        logits_u = net.decode(enc, lb, u_sl, u_yp, u_xp)
        loss = F.cross_entropy(logits_u[inv, z_b], y_b)
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_net_with_gate(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum = 0.0
    g_cnt = 0
    has_gate = isinstance(net, PriorOccV21Net)
    for st in range(0, n_sc, chunk_sc):
        en = min(n_sc, st + chunk_sc)
        idx = ((si >= st) & (si < en)).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        sl = si.index_select(0, idx) - st
        ypl = yp.index_select(0, idx)
        xpl = xp.index_select(0, idx)
        zl = z_idx.index_select(0, idx)
        pkey = (sl * NY + ypl) * NX + xpl
        ukey, inv = pkey.unique(return_inverse=True)
        u_sl = torch.div(ukey, NY * NX, rounding_mode='floor')
        u_rem = ukey - u_sl * (NY * NX)
        u_yp = torch.div(u_rem, NX, rounding_mode='floor')
        u_xp = u_rem - u_yp * NX
        enc = net.encode(f_grid[st:en], l_grid[st:en])
        if has_gate:
            raw_u, ga = net.decode(enc, l_grid[st:en], u_sl, u_yp, u_xp, return_gate=True)
            g_sum += float(ga.mean().item()) * int(ga.numel())
            g_cnt += int(ga.numel())
        else:
            raw_u = net.decode(enc, l_grid[st:en], u_sl, u_yp, u_xp)
        preds.index_copy_(0, idx, raw_u[inv, zl].argmax(dim=-1))
    mean_g = (g_sum / g_cnt) if g_cnt > 0 else float('nan')
    return preds, mean_g


@torch.no_grad()
def bench_200(specs):
    f = torch.randn(1, 36, 200, 200)
    l_g = torch.randn(1, 4, 39, 200, 200).abs()
    si = torch.zeros(22000, dtype=torch.long)
    yp = torch.randint(0, 200, (22000,))
    xp = torch.randint(0, 200, (22000,))
    for label, net in specs:
        net.eval()
        for _ in range(2):
            enc = net.encode(f, l_g)
            _ = net.decode(enc, l_g, si, yp, xp)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            enc = net.encode(f, l_g)
            _ = net.decode(enc, l_g, si, yp, xp)
            ts.append((time.perf_counter_ns() - t0) * 1e-6)
        if isinstance(net, PriorOccV21Net):
            c_dim = net.k_layers * net.c
        else:
            c_dim = 36
        mib = (c_dim * 200 * 200 * 4) / (1024 ** 2)
        print(f'[bench200] {label:16s} params={_nparams(net):7,}  200x200x16_med={float(np.median(ts)):6.2f} ms  feat_mib={mib:5.1f} MiB', flush=True)


def run(args):
    t0 = time.perf_counter()
    # (name, p_drop, builder)
    model_cfg = [
        ('bev2d_fpn',      0.0,  lambda: BEV2DBaseline(c=36, out_c=72)),
        ('bev2d_fpn_plus', 0.0,  lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
        ('v21_k4_taylor',  0.0,  lambda: PriorOccV21Net(k_layers=4, c=24, readout='taylor')),
        ('v21_k4_flat',    0.0,  lambda: PriorOccV21Net(k_layers=4, c=21, readout='flat')),
        ('v21_k4_pdrop',   0.20, lambda: PriorOccV21Net(k_layers=4, c=24, readout='taylor')),
    ]
    print('[v2.1] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, fn in model_cfg:
        print(f'  {name:16s} p_drop={pd:.2f}  TOTAL={_nparams(fn()):7,}', flush=True)

    train_ids = range(415000, 415004) if args.smoke else TRAIN
    test_ids = range(416000, 416004) if args.smoke else (range(416000, 416016) if args.quick else TEST)
    steps = 10 if args.smoke else args.steps
    seeds = (0,) if (args.smoke or args.quick) else (0, 1, 2)
    cases = ('bend',) if args.smoke else (('bend', 'yaw', 'junction') if args.quick else ('bend', 'junction', 'yaw', 'transverse', 'reverse'))
    q_modes = ('clean',) if args.smoke else ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')

    if not args.smoke:
        bench_200([(name, fn()) for name, _, fn in model_cfg[:4]])

    # Build K=4 adaptive_z + peak_pool dataset ONCE (shared across all 5 models!)
    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_layered_dataset(
        train_ids, 'train', k_layers=4, adaptive_z=True, peak_pool=True, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(train_ids))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    trained = {}
    for name, pd, fn in model_cfg:
        tm = time.perf_counter()
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            net = fn()
            trained[name].append(
                fit_net_v21(net, f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, steps, p_drop=pd))
        print(f'[v2.1] Fitted {name:16s} ({len(seeds)}s x {steps}, p_drop={pd:.2f}) in {time.perf_counter()-tm:.1f}s', flush=True)

    rows = []
    for case in cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_layered_dataset(
            test_ids, case, k_layers=4, adaptive_z=True, peak_pool=True, q_mode='clean')
        for name, _, _ in model_cfg:
            out_pairs = [predict_net_with_gate(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0])
                         for i in range(len(seeds))]
            preds = [p for p, _ in out_pairs]
            g_vals = [g for _, g in out_pairs if not math.isnan(g)]; g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
            h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
            sc = s.metrics(h.sum(1))
            g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
            print(f'[v2.1] {case:10s} {name:14s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
                  f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f} g={g_str}', flush=True)
            rows.append([case, 'clean', name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                         f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                         f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                         f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                         f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
                         '' if math.isnan(g_mean) else f'{g_mean:.4f}'])

    if not args.smoke:
        print(f'\n=== PriorOcc-v2.1 Robustness & g_agree Error-Detection (bend) ===', flush=True)
        for qm in q_modes[1:]:
            te_d, f_te, l_te, si_te, yp_te, xp_te = build_layered_dataset(
                test_ids, 'bend', k_layers=4, adaptive_z=True, peak_pool=True, q_mode=qm)
            for name, _, _ in model_cfg:
                out_pairs = [predict_net_with_gate(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0])
                             for i in range(len(seeds))]
                preds = [p for p, _ in out_pairs]
                g_vals = [g for _, g in out_pairs if not math.isnan(g)]; g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
                h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
                sc = s.metrics(h.sum(1))
                g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
                print(f'[v2.1-rob] {qm:13s} {name:14s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                      f'road={sc["road"].mean():.2f} ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                      f'car={sc["car"].mean():.2f} wall={sc["wall"].mean():.2f} g={g_str}', flush=True)
                rows.append(['bend', qm, name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                             f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                             f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                             f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                             f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
                             '' if math.isnan(g_mean) else f'{g_mean:.4f}'])

        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_agree'])
            w.writerows(rows)

    print(f'[v2.1] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v21_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
