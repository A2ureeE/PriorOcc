"""Priority 3 Experiment: Foreground-Background Mixed-Cell Joint Semantic-Depth Attribution.

Tests whether semantic-depth *correspondence* (not merely sharper marginal depth) is preserved
inside a single coarse image patch when a foreground object (ped, moto, car, cone) partially
occludes a background surface (wall, road, sidewalk, veg, truck).

Compares 4 methods across 3 seeds with identical scenes, RNG, and budget:
  - M0_independent:     J(d, c) = p_base(d) * q(c)
  - M1_sem_cond_depth:  J(d, c) = p(d | x, q) * q(c)           (SemanticDepthConditioner)
  - M2_dir_split:       J(d, c) = ray_coupling.directional_split(p(d | x, q), q(c))  [0 extra params]
  - M3_explicit_joint:  J(d, c) = p(d | x, q) * q(c | d)       [R=2 factored bilinear, O(R*(D+C))]

Reports both attribution physics (mixed-cell KL, fg@bg ghost mass, bg@fg ghost mass,
fg conditional depth MAE) AND downstream 3D occupancy (mIoU, ped, moto, car, wall).
"""
import argparse
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Direct import of standalone pure-PyTorch modules without triggering mmcv/mmdet3d
import importlib
import types

_pkg = types.ModuleType('_attr_probe')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_attr_probe.priorocc_v4')
rc = importlib.import_module('_attr_probe.ray_coupling')

# Class IDs (nuScenes 17 classes)
FG_CLASSES = (7, 6, 4, 8)          # ped, moto, car, cone
BG_CLASSES = (15, 11, 13, 16, 10)  # wall, road, sidewalk, veg, truck
EVAL_CLASSES = (4, 6, 7, 8, 10, 11, 13, 15, 16)
CLS_NAMES = {
    4: 'car', 6: 'moto', 7: 'ped', 8: 'cone',
    10: 'truck', 11: 'road', 13: 'walk', 15: 'wall', 16: 'veg',
}
CLS_HEIGHT = {
    4: 1.6, 6: 1.3, 7: 1.7, 8: 0.7,
    10: 3.1, 11: 0.0, 13: 0.1, 15: 3.5, 16: 3.2,
}

H, W = 10, 20
D_BINS = 24
D_MIN, D_MAX = 2.0, 50.0
C_SEM = 17
SUB = 4  # 4x4 sub-rays per coarse patch
D_CENTERS = torch.linspace(D_MIN + 1.0, D_MAX - 1.0, D_BINS)
# 1D BEV depth-height voxel grid for clean downstream 3D Occ evaluation
# Horizontal X maps patch column w in [0, W-1]; radial depth maps d in [0, D_BINS-1].
N_Z = 6


def _gauss_depth(d_m, sigma=1.6):
    # d_m: [...] -> [..., D_BINS]
    return (-0.5 * ((D_CENTERS.to(d_m.device) - d_m.unsqueeze(-1)) / sigma).square()).softmax(dim=-1)


def generate_mixed_scenes(n_scenes, seed):
    """Synthesize realistic multi-ray camera grids with foreground-background silhouettes.

    Each patch has 4x4 sub-rays. Interior patches are pure single-surface; silhouette boundary
    patches mix a near foreground object (`alpha in [0.25, 0.75]`) with a far background surface.
    Returns dict of tensors on CPU.
    """
    gen = torch.Generator().manual_seed(seed)
    c_feat = 24

    p_gt = torch.zeros(n_scenes, D_BINS, C_SEM, H, W)
    img_feat = torch.zeros(n_scenes, c_feat, H, W)
    sem_logits = torch.full((n_scenes, C_SEM, H, W), -4.0)
    is_mixed = torch.zeros(n_scenes, H, W, dtype=torch.bool)
    fg_cls_map = torch.full((n_scenes, H, W), -1, dtype=torch.long)
    bg_cls_map = torch.full((n_scenes, H, W), -1, dtype=torch.long)
    d_fg_map = torch.zeros(n_scenes, H, W)
    d_bg_map = torch.zeros(n_scenes, H, W)
    # 3D voxel GT: [n_scenes, D_BINS, W, N_Z] with class in 0..17 (17 = free)
    vox_gt = torch.full((n_scenes, D_BINS, W, N_Z), 17, dtype=torch.long)

    # Fixed class visual prototypes so a shallow conv encoder can infer both visual & depth cues
    proto_gen = torch.Generator().manual_seed(12345)
    cls_proto = torch.randn(C_SEM, c_feat, generator=proto_gen) * 0.8

    for si in range(n_scenes):
        # Background surface per column (realistic scene: wall/veg/truck upper, road/sidewalk lower)
        bg_col_cls = [BG_CLASSES[int(torch.randint(0, len(BG_CLASSES), (), generator=gen))] for _ in range(W)]
        bg_col_d = torch.empty(W).uniform_(22.0, 44.0, generator=gen)

        # Place 2 to 4 foreground objects per scene at distinct horizontal spans & near depths
        n_obj = int(torch.randint(2, 5, (), generator=gen))
        obj_list = []
        for _ in range(n_obj):
            c_fg = FG_CLASSES[int(torch.randint(0, len(FG_CLASSES), (), generator=gen))]
            # Horizontal float span in patch coords (so left/right edges create partial-cell mixing!)
            w_width = float(torch.empty(()).uniform_(1.4, 3.2, generator=gen)) if c_fg == 4 else float(torch.empty(()).uniform_(0.6, 1.5, generator=gen))
            w_center = float(torch.empty(()).uniform_(1.5, W - 2.5, generator=gen))
            h_top = 1 if c_fg in (4, 7) else 2
            h_bot = 8 if c_fg in (4, 7, 6) else 9
            d_fg = float(torch.empty(()).uniform_(6.0, 20.0, generator=gen))
            obj_list.append((w_center - 0.5 * w_width, w_center + 0.5 * w_width, h_top, h_bot, d_fg, c_fg))

        # Sub-pixel coordinate grids
        for y in range(H):
            for x in range(W):
                bg_c = bg_col_cls[x]
                # Ground slopes closer at bottom of image
                row_slope = 0.0 if bg_c in (15, 16, 10) else (y - 4.0) * 1.4
                d_bg = float(np.clip(bg_col_d[x].item() - row_slope, 18.0, 46.0))
                if bg_c in (11, 13):
                    d_bg = float(np.clip(28.0 - (y - 4.0) * 2.2, 16.0, 44.0))

                # Evaluate 4x4 sub-rays
                joint = torch.zeros(D_BINS, C_SEM)
                f_acc = torch.zeros(c_feat)
                fg_hit = 0
                fg_c_hit = -1
                fg_d_hit = 0.0
                for sy in range(SUB):
                    py = y + (sy + 0.5) / SUB
                    for sx in range(SUB):
                        px = x + (sx + 0.5) / SUB
                        best_d = d_bg
                        best_c = bg_c
                        is_fg = False
                        for x0, x1, y0, y1, d_fg, c_fg in obj_list:
                            if x0 <= px <= x1 and y0 <= py <= y1 and d_fg < best_d - 4.0:
                                best_d = d_fg
                                best_c = c_fg
                                is_fg = True
                        if is_fg:
                            fg_hit += 1
                            fg_c_hit = best_c
                            fg_d_hit = best_d
                        pd = _gauss_depth(torch.tensor(best_d), sigma=1.4)
                        joint[:, best_c] += pd
                        f_acc += cls_proto[best_c]
                joint /= float(SUB * SUB)
                p_gt[si, :, :, y, x] = joint

                # Marginal semantics + slight SegFormer-like noise
                q_m = joint.sum(dim=0)
                img_feat[si, :, y, x] = f_acc / float(SUB * SUB) + 0.35 * torch.randn(c_feat, generator=gen)
                # Visual depth cue (weakened slightly in mixed cells to mimic ambiguous coarse patches!)
                alpha = fg_hit / float(SUB * SUB)
                depth_cue = (alpha * fg_d_hit + (1.0 - alpha) * d_bg) / D_MAX
                img_feat[si, 0, y, x] += 2.0 * depth_cue
                img_feat[si, 1, y, x] += 2.0 * (1.0 - depth_cue)
                # Contrast feature: encodes foreground presence vs pure background
                if alpha > 0.0:
                    img_feat[si, 2, y, x] += 1.5 * alpha
                img_feat[si, 3, y, x] += 0.5 * (y / max(H - 1, 1))

                # Realistic noisy 2D semantic logits (still high quality marginal q(c))
                sl = (q_m.clamp_min(1e-4)).log() + 0.25 * torch.randn(C_SEM, generator=gen)
                sem_logits[si, :, y, x] = sl

                if 0.12 <= alpha <= 0.88:
                    is_mixed[si, y, x] = True
                    fg_cls_map[si, y, x] = fg_c_hit
                    bg_cls_map[si, y, x] = bg_c
                    d_fg_map[si, y, x] = fg_d_hit
                    d_bg_map[si, y, x] = d_bg

                # Populate 3D occupancy voxels for downstream Occ eval
                bg_db = int(torch.argmin((D_CENTERS - d_bg).abs()).item())
                bg_zt = min(N_Z, max(1, int(round(CLS_HEIGHT[bg_c] / 0.65)) + 1))
                vox_gt[si, bg_db, x, :bg_zt] = bg_c
                if fg_hit >= 2:
                    fg_db = int(torch.argmin((D_CENTERS - fg_d_hit).abs()).item())
                    fg_zt = min(N_Z, max(1, int(round(CLS_HEIGHT[fg_c_hit] / 0.65)) + 1))
                    vox_gt[si, fg_db, x, :fg_zt] = fg_c_hit

    return dict(
        p_gt=p_gt,
        img_feat=img_feat,
        sem_logits=sem_logits,
        is_mixed=is_mixed,
        fg_cls=fg_cls_map,
        bg_cls=bg_cls_map,
        d_fg=d_fg_map,
        d_bg=d_bg_map,
        vox_gt=vox_gt,
    )


class JointAttributionModel(nn.Module):
    """Unified experimental wrapper for M0 / M1 / M2 / M3."""

    def __init__(self, mode, c_feat=24, mid_c=32, rank=2):
        super().__init__()
        self.mode = mode
        self.rank = rank
        self.enc = nn.Sequential(
            nn.Conv2d(c_feat, mid_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(),
            nn.Conv2d(mid_c, mid_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(),
        )
        self.depth_head = nn.Conv2d(mid_c, D_BINS, 1)
        if mode in ('M1_sem_cond_depth', 'M2_dir_split', 'M3_explicit_joint', 'M3_occ_only'):
            self.cond = pv4.SemanticDepthConditioner(
                img_channels=mid_c, sem_channels=C_SEM, depth_channels=D_BINS, prior_drop=0.0,
            )
        if mode in ('M3_explicit_joint', 'M3_occ_only'):
            # Lightweight O(R*(D+C)) factored bilinear class-depth attribution head (zero D*C volume!)
            # Predicts depth-varying low-rank factor u(x, d) and class-specific factor v(x, c)
            self.u_net = nn.Conv2d(mid_c, rank * D_BINS, 1)
            self.v_net = nn.Conv2d(mid_c + C_SEM, rank * C_SEM, 1)
            nn.init.normal_(self.u_net.weight, std=0.02)
            nn.init.zeros_(self.u_net.bias)
            nn.init.normal_(self.v_net.weight, std=0.02)
            nn.init.zeros_(self.v_net.bias)
            self.scale = nn.Parameter(torch.tensor(2.0))

        # Lightweight downstream 3D Occ readout operating strictly on the lifted J(d, c) BEV column!
        # Input per (d, x) cell: lifted class mass [C_SEM] -> N_Z * 18 logits
        self.occ_readout = nn.Sequential(
            nn.Conv2d(C_SEM, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, N_Z * 18, 1),
        )

    def predict_joint(self, img_feat, sem_logits):
        x = self.enc(img_feat)
        q = F.softmax(sem_logits.float(), dim=1)
        if self.mode == 'M0_independent':
            p_d = F.softmax(self.depth_head(x).float(), dim=1)
            joint = p_d.unsqueeze(2) * q.unsqueeze(1)  # [B, D, C, H, W]
        elif self.mode == 'M1_sem_cond_depth':
            xg, q_u, c_u = self.cond.gate_features(x, sem_logits)
            d_log = self.cond.modulate_depth(self.depth_head(xg), q_u, c_u)
            p_d = F.softmax(d_log.float(), dim=1)
            joint = p_d.unsqueeze(2) * q.unsqueeze(1)
        elif self.mode == 'M2_dir_split':
            xg, q_u, c_u = self.cond.gate_features(x, sem_logits)
            d_log = self.cond.modulate_depth(self.depth_head(xg), q_u, c_u)
            p_d = F.softmax(d_log.float(), dim=1)
            assoc, _ = rc.directional_split(p_d, q)
            # Expand rank-1 directional split: J(d, c) = p(d)*q(c)*(1 + r(d)*t(c))
            joint = (p_d.unsqueeze(2) * q.unsqueeze(1) * (1.0 + assoc.rank.unsqueeze(2) * assoc.tilt.unsqueeze(1))).clamp_min(0.0)
            joint = joint / joint.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        elif self.mode in ('M3_explicit_joint', 'M3_occ_only'):
            xg, q_u, c_u = self.cond.gate_features(x, sem_logits)
            d_log = self.cond.modulate_depth(self.depth_head(xg), q_u, c_u)
            p_d = F.softmax(d_log.float(), dim=1)
            b, _, h, w = x.shape
            u = torch.tanh(self.u_net(xg)).view(b, self.rank, D_BINS, h, w)
            v = torch.tanh(self.v_net(torch.cat((xg, q), dim=1))).view(b, self.rank, C_SEM, h, w)
            # O(R*(D+C)) bilinear log-affinity -> strictly preserves marginal p_d(d) while assigning q(c|d)!
            aff = torch.einsum('brdhw,brchw->bdchw', u, v) * self.scale
            q_cd = F.softmax(q.clamp_min(1e-6).log().unsqueeze(1) + aff, dim=2)
            joint = p_d.unsqueeze(2) * q_cd
        else:
            raise ValueError(self.mode)
        return p_d, joint

    def forward_occ(self, joint):
        # Lift J(d, c) along height rows H into BEV [B, C_SEM, D_BINS, W]
        bev_dc = joint.sum(dim=3).permute(0, 2, 1, 3)  # [B, C, D, W]
        b = bev_dc.shape[0]
        logits = self.occ_readout(bev_dc).view(b, N_Z, 18, D_BINS, W).permute(0, 3, 4, 1, 2)
        return logits  # [B, D, W, N_Z, 18]


def _eval_attribution(model, data, device):
    model.eval()
    with torch.no_grad():
        img = data['img_feat'].to(device)
        sem = data['sem_logits'].to(device)
        p_gt = data['p_gt'].to(device)
        p_d, j_hat = model.predict_joint(img, sem)
        occ_logits = model.forward_occ(j_hat)

    mix = data['is_mixed']
    j_hat_c = j_hat.cpu()
    p_gt_c = p_gt.cpu()

    # 1. Mixed-cell KL(P_gt || P_hat)
    mi = mix.nonzero(as_tuple=False)
    kl_sum = 0.0
    fg_bg_ghost = 0.0
    bg_fg_ghost = 0.0
    fg_mae_sum = 0.0
    for idx in range(mi.shape[0]):
        si, y, x = int(mi[idx, 0]), int(mi[idx, 1]), int(mi[idx, 2])
        pg = p_gt_c[si, :, :, y, x].clamp_min(0.0)
        pg = pg / pg.sum().clamp_min(1e-8)
        ph = j_hat_c[si, :, :, y, x].clamp_min(1e-7)
        ph = ph / ph.sum()
        kl_sum += float((pg * (pg.clamp_min(1e-7).log() - ph.log())).sum().item())

        cf = int(data['fg_cls'][si, y, x])
        cb = int(data['bg_cls'][si, y, x])
        df = float(data['d_fg'][si, y, x])
        db = float(data['d_bg'][si, y, x])
        fg_bin = (D_CENTERS - df).abs() <= 4.0
        bg_bin = (D_CENTERS - db).abs() <= 4.0

        # Foreground mass leaked onto background distance & vice versa
        p_cf = ph[:, cf]
        p_cb = ph[:, cb]
        fg_bg_ghost += float((p_cf[bg_bin].sum() / p_cf.sum().clamp_min(1e-8)).item())
        bg_fg_ghost += float((p_cb[fg_bin].sum() / p_cb.sum().clamp_min(1e-8)).item())

        # Conditional foreground depth MAE: |E[d | c_fg] - d_fg|
        ed_fg = float((p_cf * D_CENTERS).sum().item() / p_cf.sum().clamp_min(1e-8).item())
        fg_mae_sum += abs(ed_fg - df)

    n_mix = max(int(mi.shape[0]), 1)
    # 2. Downstream 3D occupancy mIoU & per-class IoU
    pred = occ_logits.argmax(dim=-1).cpu()
    gt = data['vox_gt']
    ious = {}
    for cid in EVAL_CLASSES:
        inter = int(((pred == cid) & (gt == cid)).sum().item())
        union = int(((pred == cid) | (gt == cid)).sum().item())
        ious[CLS_NAMES[cid]] = 100.0 * inter / max(union, 1)
    miou = float(np.mean(list(ious.values())))
    return dict(
        kl=kl_sum / n_mix,
        fg_at_bg=100.0 * fg_bg_ghost / n_mix,
        bg_at_fg=100.0 * bg_fg_ghost / n_mix,
        fg_mae=fg_mae_sum / n_mix,
        miou=miou,
        ped=ious['ped'],
        moto=ious['moto'],
        car=ious['car'],
        wall=ious['wall'],
        n_mix=n_mix,
    )


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    print(f'[attr] device={device} steps={args.steps}', flush=True)

    tr = generate_mixed_scenes(128, seed=101)
    te = generate_mixed_scenes(64, seed=202)
    print(f'[attr] mixed boundary cells: train={int(tr["is_mixed"].sum())}  test={int(te["is_mixed"].sum())}', flush=True)

    modes = ('M0_independent', 'M1_sem_cond_depth', 'M2_dir_split', 'M3_occ_only', 'M3_explicit_joint')
    seeds = (0, 1, 2)
    raw_rows = []
    agg = {}

    # Balanced occupancy class weights (downweight dominant free class 17 so ped/moto/car are measurable; identical for all 5 methods)
    occ_w = torch.ones(18, device=device)
    occ_w[17] = 0.08
    for cid in FG_CLASSES:
        occ_w[cid] = 2.5

    for mode in modes:
        metrics_list = []
        n_params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            model = JointAttributionModel(mode).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
            rng = torch.Generator().manual_seed(sd + 999)
            model.train()
            for step in range(args.steps):
                bi = torch.randperm(tr['img_feat'].shape[0], generator=rng)[:16]
                img = tr['img_feat'][bi].to(device)
                sem = tr['sem_logits'][bi].to(device)
                pg = tr['p_gt'][bi].to(device)
                vg = tr['vox_gt'][bi].to(device)
                p_gt_marg = pg.sum(dim=2)  # [B, D, H, W]

                p_d, j_hat = model.predict_joint(img, sem)
                occ = model.forward_occ(j_hat)

                # Depth marginal loss (fair to M0/M1/M2/M3)
                loss_d = -(p_gt_marg * p_d.clamp_min(1e-7).log()).sum(dim=1).mean()
                # Joint attribution loss only for M3_explicit_joint (M3_occ_only controls for architecture without loss_j)
                loss_j = -(pg * j_hat.clamp_min(1e-7).log()).sum(dim=(1, 2)).mean() if mode == 'M3_explicit_joint' else loss_d * 0.0
                # Shared balanced downstream 3D occupancy loss
                loss_occ = F.cross_entropy(occ.reshape(-1, 18), vg.reshape(-1), weight=occ_w)
                loss = loss_d + 1.0 * loss_j + 1.0 * loss_occ
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            res = _eval_attribution(model, te, device)
            metrics_list.append(res)
            raw_rows.append([
                mode, sd, n_params,
                f'{res["kl"]:.4f}', f'{res["fg_at_bg"]:.2f}', f'{res["bg_at_fg"]:.2f}',
                f'{res["fg_mae"]:.2f}', f'{res["miou"]:.2f}',
                f'{res["ped"]:.2f}', f'{res["moto"]:.2f}', f'{res["car"]:.2f}', f'{res["wall"]:.2f}',
            ])

        def _m(k):
            return float(np.mean([r[k] for r in metrics_list]))
        agg[mode] = {k: _m(k) for k in ('kl', 'fg_at_bg', 'bg_at_fg', 'fg_mae', 'miou', 'ped', 'moto', 'car', 'wall')}
        a = agg[mode]
        print(
            f'[attr] {mode:19s} params={n_params:6,}  '
            f'KL={a["kl"]:.3f}  fg@bg={a["fg_at_bg"]:5.1f}%  bg@fg={a["bg_at_fg"]:5.1f}%  '
            f'fgMAE={a["fg_mae"]:4.2f}m  mIoU={a["miou"]:5.2f}  '
            f'ped={a["ped"]:5.2f}  moto={a["moto"]:5.2f}  car={a["car"]:5.2f}  wall={a["wall"]:5.2f}',
            flush=True,
        )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'seed', 'params', 'mixed_kl', 'fg_at_bg_pct', 'bg_at_fg_pct',
                    'fg_depth_mae_m', 'miou', 'ped', 'moto', 'car', 'wall'])
        w.writerows(raw_rows)
    print(f'[attr] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=260)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/joint_sem_depth_attribution.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
