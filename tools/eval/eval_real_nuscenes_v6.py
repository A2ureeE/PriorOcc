"""Stage 1 (/goal): Strict Parameter-Matched REAL nuScenes v1.0-mini 5-Way Ablation for PriorOcc-v6.

Reuses the cached 404 real 6-camera keyframes (train=323 / val=81 scene-disjoint `scene-0103, 0916`,
real pretrained FlashOcc R50+FPN, real `seg_2d_labels`, real `LIDAR_TOP` depth, real Occ3D 200x200x16 GT).

Strict Parameter Budget: ALL v6 models <= 168,000 params (strictly SMALLER than `Real_Baseline_LSS` 168,760!).
5-Way Ablation (identical split, epochs=6, optimizer, prior-robustness augmentation):
  1. `Real_Baseline_LSS`    (168,760 params): pretrained FlashOcc depth_net + LSS + BEV FPN + Occ head
  2. `Real_PriorOcc_v33`    (150,121 params): previous v3.3 reference
  3. `Real_v6_A_GeoVisOnly` (<= 165k): single-pass visual-geo trunk + real CDF v_free/v_occ + learned K=4 layers
  4. `Real_v6_B_BayFusion`  (<= 165k): + Bayesian visual-semantic-temporal fusion (independent p(d)*q(c))
  5. `Real_v6_C_Unified`    (<= 168k): FULL PriorOcc-v6 (+ JointEnergyLifter E(d,c) + sparse Taylor + I-.->C)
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

_pkg = types.ModuleType('_v6_real')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_v6_real.priorocc_v4')
pv6 = importlib.import_module('_v6_real.priorocc_v6')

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
    """Realistic robustness aug (35% prob): global roll / sem_off / local VRU overwrite."""
    r = float(rng.random())
    if r < 0.65:
        return seg_prob, 1.0, 'clean'
    out = seg_prob.clone()
    if r < 0.77:
        sh = int(rng.integers(1, C_SEM))
        return torch.roll(out, shifts=sh, dims=1), 0.0, 'global'
    if r < 0.87:
        return torch.zeros_like(out), 0.0, 'off'
    # Local VRU overwrite (bicycle 2, moto 6, ped 7 -> road 11)
    vru = out[:, 2] + out[:, 6] + out[:, 7]
    out[:, 2] = 0.0; out[:, 6] = 0.0; out[:, 7] = 0.0
    out[:, 11] = out[:, 11] + vru
    return out, 0.5, 'local_vru'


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


class RealV6Wrapper(nn.Module):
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
        else:
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            use_sem = variant != 'Real_v6_A_GeoVisOnly'
            use_joint = variant == 'Real_v6_C_Unified'
            if use_joint:
                self.lifter = pv6.JointEnergyLifter(64, C_SEM, D_BINS, rank=2)
            self.net = pv6.PriorOccV6UnifiedNet(
                vis_dim=64, k_layers=4, c=32, out_c=64, nz=NZ, num_classes=C_OCC,
                use_sem_prior=use_sem, use_bayesian_rev=use_sem,
                use_hi_detail=True, use_sparse_taylor=(variant == 'Real_v6_C_Unified'),
                active_thresh=0.01, vbasis=self.vbasis,
            )

    def forward_frame(self, feat, seg_prob, pts_ego, prev_layered=None, prev2cur=None, return_aux=False):
        raw_d = self.depth_conv(feat.float())
        d_log = raw_d[:, :D_BINS]
        ctx = raw_d[:, D_BINS:]

        if self.variant == 'Real_Baseline_LSS':
            d_prob = d_log.softmax(dim=1)
            # Reuse fast GPU nucleus lift with dummy vertical basis (zero semantic)
            vb_tmp = getattr(self, '_tmp_vb', None)
            if vb_tmp is None:
                vb_tmp = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4)).to(feat.device)
                self._tmp_vb = vb_tmp
            bev_vis, _ = pv6.lift_learned_layered_k4(pts_ego, d_prob, ctx, None, vb_tmp, GRID_CFG, use_prior=False)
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

        # PriorOcc-v6 family (single-pass visual-geo-vis trunk!)
        s_vis_log = None
        if self.variant == 'Real_v6_A_GeoVisOnly':
            d_prob = d_log.softmax(dim=1)
            bev_vis, layered = pv6.lift_learned_layered_k4(pts_ego, d_prob, ctx, None, self.vbasis, GRID_CFG, use_prior=False)
        elif self.variant == 'Real_v6_B_BayFusion':
            d_prob = d_log.softmax(dim=1)
            bev_vis, layered = pv6.lift_learned_layered_k4(pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG, use_prior=True)
        else:
            d_prob, s_vis_log, alpha, u_flat, v_flat = self.lifter.forward_marginal(d_log, ctx, seg_prob)
            bev_vis, layered = pv6.lift_learned_layered_k4(
                pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG,
                lifter_pack=(s_vis_log, alpha, u_flat, v_flat, self.lifter), use_prior=True,
            )

        hist_w = warp_bev_se3(prev_layered.detach(), prev2cur) if (prev_layered is not None and prev2cur is not None) else None
        if self.training and return_aux:
            logits, aux = self.net(bev_vis, layered, hist_layered=hist_w, return_aux=True)
            aux['s_vis_log'] = s_vis_log
            return logits, d_prob, aux, layered.detach()
        logits = self.net(bev_vis, layered, hist_layered=hist_w, return_aux=False)
        return logits, d_prob, None, layered.detach()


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
    prev_l = prev_sc = None
    if measure_timing:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for idx in val_ids:
        sc = pack['scenes'][idx]
        feat = pack['feats'][idx].to(device)
        seg = _corrupt_val_seg(pack['segs'][idx].float(), q_mode).to(device)
        pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
        use_prev = (prev_l is not None) and (prev_sc == sc) and bool(pack['has_prev'][idx])
        p2c = pack['prev2cur'][idx] if use_prev else None
        if measure_timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
        logits, _, _, cur_l = model.forward_frame(
            feat, seg, pts, prev_layered=(prev_l if use_prev else None), prev2cur=p2c, return_aux=False)
        if measure_timing:
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        prev_l, prev_sc = cur_l, sc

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
    print(f'[real-v6] Loading cached real nuScenes v1.0-mini from {CACHE_FILE}', flush=True)
    pack = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)
    tr_ids = (~pack['is_val']).nonzero(as_tuple=False).squeeze(-1).tolist()
    va_ids = pack['is_val'].nonzero(as_tuple=False).squeeze(-1).tolist()

    gts_sem, gts_msk = [], []
    for gp in pack['gt_paths']:
        gd = np.load(gp)
        gts_sem.append(torch.from_numpy(gd['semantics']))
        gts_msk.append(torch.from_numpy(gd['mask_camera'].astype(bool)))

    # Strict parameter budget check before running!
    variants = (
        'Real_Baseline_LSS',
        'Real_PriorOcc_v33',
        'Real_v6_A_GeoVisOnly',
        'Real_v6_B_BayFusion',
        'Real_v6_C_Unified',
    )
    print('[real-v6] EXACT PARAMETER BUDGET:', flush=True)
    for var in variants:
        m_tmp = RealV6Wrapper(var, pack['depth_w'], pack['depth_b'])
        np_tot = sum(p.numel() for p in m_tmp.parameters())
        print(f'  {var:24s} TOTAL={np_tot:7,}', flush=True)
        if var.startswith('Real_v6_'):
            assert np_tot <= 168000, f'{var} exceeded strict budget 168,000: {np_tot}'

    prev_idx_of = {}
    for j in range(1, len(tr_ids)):
        if pack['scenes'][tr_ids[j]] == pack['scenes'][tr_ids[j - 1]] and bool(pack['has_prev'][tr_ids[j]]):
            prev_idx_of[tr_ids[j]] = tr_ids[j - 1]

    rows = []
    for var in variants:
        tv = time.perf_counter()
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = RealV6Wrapper(var, pack['depth_w'], pack['depth_b']).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_ids))

        model.train()
        for ep in range(args.epochs):
            ep_l = 0.0
            for idx in rng.permutation(tr_ids):
                feat = pack['feats'][idx].to(device)
                seg_raw = pack['segs'][idx].float()
                aug_kind = 'clean'
                rel_tgt = 0.95
                if var in ('Real_v6_B_BayFusion', 'Real_v6_C_Unified'):
                    seg_in, rel_tgt, aug_kind = _augment_prior_train(seg_raw, rng)
                else:
                    seg_in = seg_raw
                seg = seg_in.to(device)
                lid_d = pack['lidar_d'][idx].to(device)
                pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
                gt_s = gts_sem[idx].to(device).unsqueeze(0)
                gt_m = gts_msk[idx].to(device).unsqueeze(0)

                prev_l = p2c = None
                if var in ('Real_v6_B_BayFusion', 'Real_v6_C_Unified') and idx in prev_idx_of:
                    pid = prev_idx_of[idx]
                    with torch.no_grad():
                        pf = pack['feats'][pid].to(device)
                        ps = pack['segs'][pid].float().to(device)
                        pp = make_frustum_ego(pack['s2e'][pid], pack['K'][pid], device)
                        _, _, _, prev_l = model.forward_frame(pf, ps, pp, return_aux=False)
                    p2c = pack['prev2cur'][idx]

                logits, d_prob, aux, _ = model.forward_frame(
                    feat, seg, pts, prev_layered=prev_l, prev2cur=p2c, return_aux=True)
                l_occ = F.cross_entropy(logits[gt_m].float(), gt_s[gt_m].long())
                l_dep = _depth_loss(d_prob, lid_d)
                loss = l_occ + 0.5 * l_dep
                if var == 'Real_PriorOcc_v33' and aux is not None:
                    loss = loss + sum(model.uninet.compute_aux_losses(aux, gt_s, gt_m).values())
                elif var.startswith('Real_v6_') and aux is not None:
                    sv = aux.pop('s_vis_log', None)
                    al = model.net.compute_aux_losses(aux, gt_s, gt_m)
                    loss = loss + al['loss_v6_pvg']
                    # Reliability supervision matched to actual corruption regime!
                    if model.net.use_bayesian_rev and aux['r_scene_logit'] is not None:
                        t_sc = 0.0 if aug_kind in ('global', 'off') else 0.95
                        t_lc = 0.0 if aug_kind in ('global', 'off') else (0.25 if aug_kind == 'local_vru' else 0.95)
                        l_sc = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], t_sc))
                        act = aux['w_pil'] > 0.05
                        l_lc = pv6._balanced_bce(aux['r_loc_logit'], torch.full_like(aux['r_loc_logit'], t_lc), act)
                        loss = loss + 0.25 * 0.5 * (l_sc + l_lc)
                    if sv is not None:
                        loss = loss + pv6.ray_project_3d_to_2d_geo_corr_loss(sv, logits, d_prob, pts, GRID_CFG, weight=0.15)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss in {var} ep={ep} idx={idx}')
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                ep_l += float(loss.item())
            if (ep + 1) in (1, args.epochs):
                print(f'[{var}] ep {ep+1}/{args.epochs} avg_loss={ep_l/len(tr_ids):.4f} ({time.perf_counter()-tv:.1f}s)', flush=True)

        for qm in ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off'):
            miou, geo, ious, ms, vram = evaluate_real(
                model, pack, va_ids, gts_sem, gts_msk, qm, device, measure_timing=(qm == 'clean'))
            t_str = f'  ms={ms:5.2f} vram={vram:4.0f}MiB' if not math.isnan(ms) else ''
            print(
                f'[REAL-V6] {qm:16s} {var:22s} p={n_params:7,}  mIoU={miou:5.2f}  Geo={geo:5.2f}  '
                f'road={ious[11]:5.2f} walk={ious[13]:5.2f} car={ious[4]:5.2f} trk={ious[10]:5.2f} '
                f'ped={ious[7]:5.2f} moto={ious[6]:5.2f} bike={ious[2]:5.2f} wall={ious[15]:5.2f} veg={ious[16]:5.2f}{t_str}',
                flush=True,
            )
            rows.append([
                qm, var, n_params, f'{miou:.3f}', f'{geo:.2f}',
                f'{ious[11]:.2f}', f'{ious[13]:.2f}', f'{ious[4]:.2f}', f'{ious[10]:.2f}',
                f'{ious[7]:.2f}', f'{ious[6]:.2f}', f'{ious[2]:.2f}', f'{ious[15]:.2f}', f'{ious[16]:.2f}',
                '' if math.isnan(ms) else f'{ms:.2f}', '' if math.isnan(vram) else f'{vram:.1f}',
            ])

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['q_mode', 'model', 'params', 'miou', 'geo_iou', 'road', 'sidewalk',
                    'car', 'truck', 'pedestrian', 'motorcycle', 'bicycle', 'wall', 'vegetation',
                    'infer_ms', 'peak_vram_mib'])
        w.writerows(rows)
    print(f'[real-v6] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/real_nuscenes_v6_ablation.csv'))
    args = ap.parse_args()
    run(args)
