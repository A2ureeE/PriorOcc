"""Stage 2 (/goal): Strict 2-Seed Parameter-Matched REAL nuScenes v1.0-mini Benchmark for PriorOcc-v7.

Compares 4 models across 2 seeds (0, 1), 6 epochs, identical `323 train / 81 val` keyframes
(`scene-0103, scene-0916`), real Occ3D `200x200x16` GT, RTX 5060:
  1. `Real_Baseline_LSS`       (168,760 params): FlashOcc LSS baseline
  2. `Real_PriorOcc_v33`       (150,129 params): previous v3.3
  3. `Real_PriorOcc_v6_C`      (159,234 params): v6 unified single-pass
  4. `Real_PriorOcc_v7_Unified`(<= 165,000 params): v7 Decoupled Geo-Sem + fused 71-ch lift
     + direct `vis_2d_ce` + `I -.-> C` + exact spatial binary corruption mask for `1/2x` `r_loc`!
"""
import argparse
import csv
import importlib
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_pkg = types.ModuleType('_v7_real')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_v7_real.priorocc_v4')
pv6 = importlib.import_module('_v7_real.priorocc_v6')
pv7 = importlib.import_module('_v7_real.priorocc_v7')

CACHE_FILE = Path('/mnt/c/Users/A2ure1/.gemini/antigravity/brain/80098c9c-f1d5-4c56-b5d2-5cf46c240d80/scratch/nusc_mini_cache/index_v1.pt')

IMG_H, IMG_W = 256, 704
FH, FW = 16, 44
DOWNSAMPLE = 16
D_MIN, D_MAX, D_STEP = 1.0, 45.0, 0.5
D_BINS = 88
GRID_CFG = dict(x=(-40.0, 40.0, 0.4), y=(-40.0, 40.0, 0.4), z=(-1.0, 5.4, 0.4))
NX, NY, NZ = 200, 200, 16
C_SEM, C_OCC = 17, 18


def make_frustum_ego(s2e, K, device):
    d_vals = (torch.arange(D_BINS, device=device, dtype=torch.float32) + 0.5) * D_STEP + D_MIN
    us = (torch.arange(FW, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    vs = (torch.arange(FH, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    dd, vv, uu = torch.meshgrid(d_vals, vs, us, indexing='ij')
    pts_pix = torch.stack((uu * dd, vv * dd, dd), dim=-1).view(1, -1, 3)
    comb = torch.matmul(s2e[:, :3, :3].float().to(device), torch.linalg.inv(K.float().to(device)))
    t = s2e[:, :3, 3].float().to(device)
    return (torch.matmul(pts_pix, comb.transpose(1, 2)) + t[:, None, :]).view(6, D_BINS, FH, FW, 3)


def warp_bev_se3(bev, prev2cur):
    x0, x1, dx = GRID_CFG['x']; y0, y1, dy = GRID_CFG['y']
    ys = torch.arange(NY, device=bev.device, dtype=torch.float32) * dy + y0 + 0.5 * dy
    xs = torch.arange(NX, device=bev.device, dtype=torch.float32) * dx + x0 + 0.5 * dx
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    c2p = torch.linalg.inv(prev2cur.float().to(bev.device))
    xp = c2p[0, 0] * xx + c2p[0, 1] * yy + c2p[0, 3]
    yp = c2p[1, 0] * xx + c2p[1, 1] * yy + c2p[1, 3]
    grid = torch.stack((2.0 * (xp - x0) / (x1 - x0) - 1.0, 2.0 * (yp - y0) / (y1 - y0) - 1.0), dim=-1).unsqueeze(0)
    return F.grid_sample(bev.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)


def _augment_prior_train(seg_prob, rng):
    """Returns `(seg_in, aug_kind)` where `aug_kind in ('clean','global','off','local_vru')`."""
    r = float(rng.random())
    if r < 0.60:
        return seg_prob, 'clean'
    out = seg_prob.clone()
    if r < 0.74:
        return torch.roll(out, shifts=int(rng.integers(1, C_SEM)), dims=1), 'global'
    if r < 0.85:
        return torch.zeros_like(out), 'off'
    vru = out[:, 2] + out[:, 6] + out[:, 7]
    out[:, 2] = 0.0; out[:, 6] = 0.0; out[:, 7] = 0.0
    out[:, 11] = out[:, 11] + vru
    return out, 'local_vru'


def _corrupt_val_seg(seg_prob, q_mode):
    if q_mode == 'clean':
        return seg_prob
    out = seg_prob.clone()
    if q_mode == 'local_vru_miss':
        vru = out[:, 2] + out[:, 6] + out[:, 7]
        out[:, 2] = 0.0; out[:, 6] = 0.0; out[:, 7] = 0.0
        out[:, 11] = out[:, 11] + vru
        return out
    if q_mode == 'global_sem_wrong':
        return torch.roll(out, shifts=5, dims=1)
    if q_mode == 'sem_off':
        return torch.zeros_like(out)
    raise ValueError(q_mode)


class RealV7BenchModel(nn.Module):
    def __init__(self, variant, depth_w, depth_b):
        super().__init__()
        self.variant = variant
        self.depth_conv = nn.Conv2d(256, D_BINS + 64, 1)
        with torch.no_grad():
            self.depth_conv.weight.copy_(depth_w)
            self.depth_conv.bias.copy_(depth_b)

        if variant == 'Real_Baseline_LSS':
            self.bev_fpn = nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            )
            self.head = nn.Conv2d(64, NZ * C_OCC, 1)
        elif variant == 'Real_PriorOcc_v33':
            self.cond = pv4.SemanticDepthConditioner(64, C_SEM, D_BINS, prior_drop=0.15)
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            self.uninet = pv4.PriorOccUniNet(64, 4, 12, 32, 64, NZ, C_OCC, (-1.0, 5.4),
                                             warm_start_residual=False, gate_warmup_steps=200)
        elif variant == 'Real_PriorOcc_v6_C':
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            self.lifter = pv6.JointEnergyLifter(64, C_SEM, D_BINS, rank=2)
            self.net = pv6.PriorOccV6UnifiedNet(
                64, 4, 32, 64, NZ, C_OCC, True, True, True, True, 0.01, self.vbasis,
            )
        else:
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            self.lifter = pv7.JointEnergyLifterV7(64, C_SEM, D_BINS, rank=2)
            self.net = pv7.PriorOccV7DecoupledNet(
                vis_dim=64, k_layers=4, c=32, out_c_geo=24, out_c_sem=40,
                nz=NZ, num_classes=C_OCC, use_sem_prior=True, use_bayesian_rev=True,
                use_hi_detail=True, use_sparse_taylor=True, active_thresh=0.01, vbasis=self.vbasis,
            )

    def forward_frame(self, feat, seg_prob, pts_ego, prev_state=None, prev2cur=None, return_aux=False):
        raw_d = self.depth_conv(feat.float())
        d_log, ctx = raw_d[:, :D_BINS], raw_d[:, D_BINS:]

        if self.variant == 'Real_Baseline_LSS':
            d_prob = d_log.softmax(dim=1)
            vb_tmp = getattr(self, '_vb_tmp', None)
            if vb_tmp is None:
                vb_tmp = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4)).to(feat.device)
                self._vb_tmp = vb_tmp
            bev_vis, _ = pv7.lift_compact_v7(pts_ego, d_prob, ctx, None, vb_tmp, GRID_CFG, use_prior=False)
            logits = self.head(self.bev_fpn(bev_vis)).view(1, NZ, C_OCC, NY, NX).permute(0, 4, 3, 1, 2)
            return logits, d_prob, None, None

        if self.variant == 'Real_PriorOcc_v33':
            has_s = seg_prob.sum(dim=1, keepdim=True) > 0.01
            sem_log = torch.where(has_s, seg_prob.float().clamp_min(1e-5).log(), torch.zeros_like(seg_prob.float()))
            ctx_g, q_u, c_u = self.cond.gate_features(ctx, sem_log)
            d_prob = self.cond.modulate_depth(d_log, q_u, c_u).softmax(dim=1)
            bev_vis, layered = pv6.lift_learned_layered_k4(pts_ego, d_prob, ctx_g, q_u, self.vbasis, GRID_CFG, use_prior=True)
            if self.training and return_aux:
                logits, aux = self.uninet(layered, bev_vis, base_logits=None, mode='moe', return_aux=True)
                return logits, d_prob, aux, layered.detach()
            return self.uninet(layered, bev_vis, base_logits=None, mode='moe', return_aux=False), d_prob, None, layered.detach()

        d_prob, s_vis_log, alpha, u_flat, v_flat = self.lifter.forward_marginal(d_log, ctx, seg_prob)
        hist_w = warp_bev_se3(prev_state.detach(), prev2cur) if (prev_state is not None and prev2cur is not None) else None
        if self.variant == 'Real_PriorOcc_v6_C':
            bev_vis, state = pv6.lift_learned_layered_k4(
                pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG,
                lifter_pack=(s_vis_log, alpha, u_flat, v_flat, self.lifter), use_prior=True,
            )
            if self.training and return_aux:
                logits, aux = self.net(bev_vis, state, hist_layered=hist_w, return_aux=True)
                aux['s_vis_log'] = s_vis_log
                return logits, d_prob, aux, state.detach()
            return self.net(bev_vis, state, hist_layered=hist_w, return_aux=False), d_prob, None, state.detach()

        # Real_PriorOcc_v7_Unified (fused 2-op 71-ch lift + decoupled geo/sem single-pass!)
        bev_vis, state = pv7.lift_compact_v7(
            pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG,
            lifter_pack=(s_vis_log, alpha, u_flat, v_flat, self.lifter), use_prior=True,
        )
        if self.training and return_aux:
            logits, aux = self.net(bev_vis, state, hist_compact=hist_w, return_aux=True)
            aux['s_vis_log'] = s_vis_log
            return logits, d_prob, aux, state.detach()
        return self.net(bev_vis, state, hist_compact=hist_w, return_aux=False), d_prob, None, state.detach()


def _depth_loss(d_prob, lidar_d):
    valid = (lidar_d >= D_MIN) & (lidar_d < D_MAX)
    if not bool(valid.any().item()):
        return d_prob.sum() * 0.0
    bin_idx = ((lidar_d[valid] - D_MIN) / D_STEP).long().clamp(0, D_BINS - 1)
    return F.nll_loss(d_prob.permute(0, 2, 3, 1)[valid].clamp_min(1e-6).log(), bin_idx)


@torch.no_grad()
def evaluate_real(model, pack, val_ids, gts_sem, gts_msk, q_mode, device, measure_timing=False):
    model.eval()
    inter = np.zeros(C_OCC, dtype=np.int64)
    union = np.zeros(C_OCC, dtype=np.int64)
    geo_i = geo_u = 0
    times_ms = []
    prev_st = prev_sc = None
    if measure_timing:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for idx in val_ids:
        sc = pack['scenes'][idx]
        feat = pack['feats'][idx].to(device)
        seg = _corrupt_val_seg(pack['segs'][idx].float(), q_mode).to(device)
        pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
        use_prev = (prev_st is not None) and (prev_sc == sc) and bool(pack['has_prev'][idx])
        p2c = pack['prev2cur'][idx] if use_prev else None
        if measure_timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
        logits, _, _, cur_st = model.forward_frame(
            feat, seg, pts, prev_state=(prev_st if use_prev else None), prev2cur=p2c, return_aux=False)
        if measure_timing:
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        prev_st, prev_sc = cur_st, sc

        pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
        mc = gts_msk[idx].numpy()
        p_v, g_v = pred[mc], gts_sem[idx].numpy()[mc]
        for c in range(C_SEM):
            inter[c] += int(((p_v == c) & (g_v == c)).sum())
            union[c] += int(((p_v == c) | (g_v == c)).sum())
        gp, gg = p_v < C_SEM, g_v < C_SEM
        geo_i += int((gp & gg).sum())
        geo_u += int((gp | gg).sum())

    ious = np.array([100.0 * inter[c] / max(union[c], 1) for c in range(C_SEM)])
    miou = float(ious[union[:C_SEM] > 0].mean())
    geo_iou = 100.0 * geo_i / max(geo_u, 1)
    med_ms = float(np.median(times_ms[5:])) if (measure_timing and len(times_ms) > 5) else float('nan')
    vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if measure_timing else float('nan')
    return miou, geo_iou, ious, med_ms, vram


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pack = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)
    tr_ids = (~pack['is_val']).nonzero(as_tuple=False).squeeze(-1).tolist()
    va_ids = pack['is_val'].nonzero(as_tuple=False).squeeze(-1).tolist()
    gts_sem, gts_msk = [], []
    for gp in pack['gt_paths']:
        gd = np.load(gp)
        gts_sem.append(torch.from_numpy(gd['semantics']))
        gts_msk.append(torch.from_numpy(gd['mask_camera'].astype(bool)))

    variants = ('Real_Baseline_LSS', 'Real_PriorOcc_v33', 'Real_PriorOcc_v6_C', 'Real_PriorOcc_v7_Unified')
    print('[real-v7] EXACT PARAMETER BUDGET:', flush=True)
    for var in variants:
        mt = RealV7BenchModel(var, pack['depth_w'], pack['depth_b'])
        np_t = sum(p.numel() for p in mt.parameters())
        print(f'  {var:26s} TOTAL={np_t:7,}', flush=True)
        if var == 'Real_PriorOcc_v7_Unified':
            assert np_t <= 165000, f'v7 exceeded 165,000 budget: {np_t}'

    prev_idx_of = {}
    for j in range(1, len(tr_ids)):
        if pack['scenes'][tr_ids[j]] == pack['scenes'][tr_ids[j - 1]] and bool(pack['has_prev'][tr_ids[j]]):
            prev_idx_of[tr_ids[j]] = tr_ids[j - 1]

    raw_rows = []
    agg = {}
    seeds = tuple(range(args.n_seeds))
    for var in variants:
        agg[var] = {qm: [] for qm in ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off')}
        for sd in seeds:
            tv = time.perf_counter()
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            model = RealV7BenchModel(var, pack['depth_w'], pack['depth_b']).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_ids))

            model.train()
            for ep in range(args.epochs):
                for idx in rng.permutation(tr_ids):
                    feat = pack['feats'][idx].to(device)
                    seg_raw = pack['segs'][idx].float()
                    aug_kind = 'clean'
                    if var in ('Real_PriorOcc_v6_C', 'Real_PriorOcc_v7_Unified'):
                        seg_in, aug_kind = _augment_prior_train(seg_raw, rng)
                    else:
                        seg_in = seg_raw
                    seg = seg_in.to(device)
                    lid_d = pack['lidar_d'][idx].to(device)
                    pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
                    gt_s = gts_sem[idx].to(device).unsqueeze(0)
                    gt_m = gts_msk[idx].to(device).unsqueeze(0)

                    prev_st = p2c = None
                    if var in ('Real_PriorOcc_v6_C', 'Real_PriorOcc_v7_Unified') and idx in prev_idx_of:
                        pid = prev_idx_of[idx]
                        with torch.no_grad():
                            _, _, _, prev_st = model.forward_frame(
                                pack['feats'][pid].to(device), pack['segs'][pid].float().to(device),
                                make_frustum_ego(pack['s2e'][pid], pack['K'][pid], device), return_aux=False)
                        p2c = pack['prev2cur'][idx]

                    logits, d_prob, aux, _ = model.forward_frame(
                        feat, seg, pts, prev_state=prev_st, prev2cur=p2c, return_aux=True)
                    loss = F.cross_entropy(logits[gt_m].float(), gt_s[gt_m].long()) + 0.5 * _depth_loss(d_prob, lid_d)

                    if var == 'Real_PriorOcc_v33' and aux is not None:
                        loss = loss + sum(model.uninet.compute_aux_losses(aux, gt_s, gt_m).values())
                    elif var == 'Real_PriorOcc_v6_C' and aux is not None:
                        sv = aux.pop('s_vis_log', None)
                        loss = loss + model.net.compute_aux_losses(aux, gt_s, gt_m)['loss_v6_pvg']
                        t_sc = 0.0 if aug_kind in ('global', 'off') else 0.95
                        t_lc = 0.0 if aug_kind in ('global', 'off') else (0.25 if aug_kind == 'local_vru' else 0.95)
                        l_sc = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], t_sc))
                        l_lc = pv6._balanced_bce(aux['r_loc_logit'], torch.full_like(aux['r_loc_logit'], t_lc), aux['w_pil'] > 0.05)
                        loss = loss + 0.25 * 0.5 * (l_sc + l_lc)
                        loss = loss + pv6.ray_project_3d_to_2d_geo_corr_loss(sv, logits, d_prob, pts, GRID_CFG, weight=0.15)
                    elif var == 'Real_PriorOcc_v7_Unified' and aux is not None:
                        sv = aux.pop('s_vis_log', None)
                        loss = loss + model.net.compute_pvg_loss(aux['p_vg_log'], gt_s, gt_m, weight=0.25)
                        # Exact spatial binary corruption mask for 1/2x r_loc!
                        t_sc = 0.0 if aug_kind in ('global', 'off') else 0.95
                        l_sc = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], t_sc))
                        rl = aux['r_loc_logit']
                        if aug_kind in ('global', 'off'):
                            t_lc = torch.zeros_like(rl)
                        elif aug_kind == 'local_vru':
                            # Strictly 0.0 on actual 3D VRU pillars (bike 2, moto 6, ped 7), 0.95 elsewhere!
                            vru_3d = ((gt_s == 2) | (gt_s == 6) | (gt_s == 7)).any(dim=3).float().permute(0, 2, 1).unsqueeze(1)  # [1, 1, Y, X]
                            vru_h = (F.max_pool2d(vru_3d, 2, ceil_mode=True) > 0.5)
                            t_lc = torch.where(vru_h, torch.zeros_like(rl), torch.full_like(rl, 0.95))
                        else:
                            t_lc = torch.full_like(rl, 0.95)
                        l_lc = pv6._balanced_bce(rl, t_lc, aux['w_pil_h'] > 0.05)
                        loss = loss + 0.25 * 0.5 * (l_sc + l_lc)
                        # Direct visual-2D calibration + training-only I -.-> C 3D->2D geo correction
                        loss = loss + model.lifter.vis_2d_ce_loss(sv, seg_raw.to(device), weight=0.25)
                        loss = loss + pv6.ray_project_3d_to_2d_geo_corr_loss(sv, logits, d_prob, pts, GRID_CFG, weight=0.15)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss in {var} sd={sd} ep={ep} idx={idx}')
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    sched.step()
            print(f'[{var}] seed={sd} trained {args.epochs}ep in {time.perf_counter()-tv:.1f}s', flush=True)
            for qm in ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off'):
                miou, geo, ious, ms, vram = evaluate_real(model, pack, va_ids, gts_sem, gts_msk, qm, device, measure_timing=(qm == 'clean' and sd == 0))
                agg[var][qm].append((miou, geo, ious, ms, vram, n_params))
                raw_rows.append([qm, var, sd, n_params, f'{miou:.3f}', f'{geo:.2f}',
                                 f'{ious[11]:.2f}', f'{ious[13]:.2f}', f'{ious[4]:.2f}', f'{ious[10]:.2f}',
                                 f'{ious[7]:.2f}', f'{ious[6]:.2f}', f'{ious[2]:.2f}', f'{ious[15]:.2f}', f'{ious[16]:.2f}',
                                 '' if math.isnan(ms) else f'{ms:.2f}', '' if math.isnan(vram) else f'{vram:.1f}'])

        print(f'--- {args.n_seeds}-SEED MEAN: {var} ---', flush=True)
        for qm in ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off'):
            rs = agg[var][qm]
            mm = float(np.mean([r[0] for r in rs]))
            mg = float(np.mean([r[1] for r in rs]))
            mi = np.mean([r[2] for r in rs], axis=0)
            ms0, vr0, np0 = rs[0][3], rs[0][4], rs[0][5]
            t_str = f'  ms={ms0:5.2f} vram={vr0:4.0f}MiB' if not math.isnan(ms0) else ''
            print(f'[REAL-V7-MEAN] {qm:16s} {var:24s} p={np0:7,}  mIoU={mm:5.2f}  Geo={mg:5.2f}  '
                  f'road={mi[11]:5.2f} walk={mi[13]:5.2f} car={mi[4]:5.2f} trk={mi[10]:5.2f} '
                  f'ped={mi[7]:5.2f} wall={mi[15]:5.2f} veg={mi[16]:5.2f}{t_str}', flush=True)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['q_mode', 'model', 'seed', 'params', 'miou', 'geo_iou', 'road', 'sidewalk',
                    'car', 'truck', 'pedestrian', 'motorcycle', 'bicycle', 'wall', 'vegetation',
                    'infer_ms', 'peak_vram_mib'])
        w.writerows(raw_rows)
    print(f'[real-v7] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--n-seeds', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/real_nuscenes_v7_2seed.csv'))
    args = ap.parse_args()
    run(args)
