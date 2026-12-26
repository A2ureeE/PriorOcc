"""Stage 2 (/goal): Multi-Frame End-to-End 2D -> 3D -> 4D Joint Lifting + Temporal Belief Revision.

Evaluates 5 methods across 3 seeds on 3-frame (t-1, t, t+1) multi-ray camera sequences with
ego motion, moving foreground VRUs (ped, moto, car, cone) partially occluding background
surfaces (wall, road, sidewalk, veg, truck), and exact sub-pixel P_gt(d, c) + 3D/4D Occ GT:
  - M0_independent:         p_base(d) * q_t(c)
  - M1_sem_cond_depth:      SemanticDepthConditioner p(d | x, q_t) * q_t(c)
  - M2_dir_split:           ray_coupling.directional_split (0 extra params)
  - M3_JSDL_single:         FactoredJointLifter O(R*(D+C)) R=2 (NO loss_j, occ CE + depth only!)
  - M4_JSDL_TempBeliefRev:  FactoredJointLifter + Closed-Loop Geo-Vis-Temporal Belief Revision
                            warping t-1 lifted semantic evidence into frame t via ego pose!

Tests:
  - Clean frame t (mixed-cell KL, fg@bg, bg@fg, fgMAE, 3D mIoU, ped, moto, car, and t+1 4D mIoU)
  - Local VRU prior corruption on frame t (ped/moto overwritten as road/wall while t-1 intact)
  - Global wrong 2D semantic prior on frame t (class-shifted while t-1 intact)
"""
import argparse
import csv
import importlib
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

_pkg = types.ModuleType('_v5_e2e')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_v5_e2e.priorocc_v4')
rc = importlib.import_module('_v5_e2e.ray_coupling')

FG_CLASSES = (7, 6, 4, 8)          # ped, moto, car, cone
BG_CLASSES = (15, 11, 13, 16, 10)  # wall, road, sidewalk, veg, truck
EVAL_CLASSES = (4, 6, 7, 8, 10, 11, 13, 15, 16)
CLS_NAMES = {4: 'car', 6: 'moto', 7: 'ped', 8: 'cone', 10: 'truck', 11: 'road', 13: 'walk', 15: 'wall', 16: 'veg'}
CLS_HEIGHT = {4: 1.6, 6: 1.3, 7: 1.7, 8: 0.7, 10: 3.1, 11: 0.0, 13: 0.1, 15: 3.5, 16: 3.2}

H, W = 10, 20
D_BINS = 24
D_MIN, D_MAX = 2.0, 50.0
C_SEM = 17
SUB = 4
N_Z = 6
D_CENTERS = torch.linspace(D_MIN + 1.0, D_MAX - 1.0, D_BINS)


def _gauss_depth(d_m, sigma=1.4):
    return (-0.5 * ((D_CENTERS - d_m) / sigma).square()).softmax(dim=-1)


def _render_frame(bg_col_cls, bg_col_d, obj_list, ego_shift_d, ego_shift_w, cls_proto, gen, c_feat=24):
    """Render one frame's 4x4 sub-ray exact joint P_gt(d, c), features, logits, and 3D Occ GT."""
    p_gt = torch.zeros(D_BINS, C_SEM, H, W)
    img_feat = torch.zeros(c_feat, H, W)
    sem_logits = torch.full((C_SEM, H, W), -4.0)
    is_mixed = torch.zeros(H, W, dtype=torch.bool)
    fg_cls_map = torch.full((H, W), -1, dtype=torch.long)
    bg_cls_map = torch.full((H, W), -1, dtype=torch.long)
    d_fg_map = torch.zeros(H, W)
    d_bg_map = torch.zeros(H, W)
    vox_gt = torch.full((D_BINS, W, N_Z), 17, dtype=torch.long)

    shifted_objs = [
        (x0 + ego_shift_w + vw, x1 + ego_shift_w + vw, yt, yb, max(4.0, df - ego_shift_d + vd), cf)
        for (x0, x1, yt, yb, df, cf, vd, vw) in obj_list
    ]
    for y in range(H):
        for x in range(W):
            src_col = int(np.clip(round(x - ego_shift_w), 0, W - 1))
            bg_c = bg_col_cls[src_col]
            row_slope = 0.0 if bg_c in (15, 16, 10) else (y - 4.0) * 1.4
            d_bg = float(np.clip(bg_col_d[src_col] - ego_shift_d - row_slope, 16.0, 46.0))
            if bg_c in (11, 13):
                d_bg = float(np.clip(28.0 - ego_shift_d - (y - 4.0) * 2.2, 14.0, 44.0))

            joint = torch.zeros(D_BINS, C_SEM)
            f_acc = torch.zeros(c_feat)
            fg_hit, fg_c_hit, fg_d_hit = 0, -1, 0.0
            for sy in range(SUB):
                py = y + (sy + 0.5) / SUB
                for sx in range(SUB):
                    px = x + (sx + 0.5) / SUB
                    best_d, best_c, is_fg = d_bg, bg_c, False
                    for x0, x1, y0, y1, df, cf in shifted_objs:
                        if x0 <= px <= x1 and y0 <= py <= y1 and df < best_d - 4.0:
                            best_d, best_c, is_fg = df, cf, True
                    if is_fg:
                        fg_hit += 1
                        fg_c_hit, fg_d_hit = best_c, best_d
                    joint[:, best_c] += _gauss_depth(best_d, sigma=1.4)
                    f_acc += cls_proto[best_c]
            joint /= float(SUB * SUB)
            p_gt[:, :, y, x] = joint

            q_m = joint.sum(dim=0)
            alpha = fg_hit / float(SUB * SUB)
            img_feat[:, y, x] = f_acc / float(SUB * SUB) + 0.35 * torch.randn(c_feat, generator=gen)
            dcue = (alpha * fg_d_hit + (1.0 - alpha) * d_bg) / D_MAX
            img_feat[0, y, x] += 2.0 * dcue
            img_feat[1, y, x] += 2.0 * (1.0 - dcue)
            if alpha > 0.0:
                img_feat[2, y, x] += 1.5 * alpha
            img_feat[3, y, x] += 0.5 * (y / max(H - 1, 1))
            sem_logits[:, y, x] = q_m.clamp_min(1e-4).log() + 0.25 * torch.randn(C_SEM, generator=gen)

            if 0.12 <= alpha <= 0.88:
                is_mixed[y, x] = True
                fg_cls_map[y, x] = fg_c_hit
                bg_cls_map[y, x] = bg_c
                d_fg_map[y, x] = fg_d_hit
                d_bg_map[y, x] = d_bg

            bg_db = int(torch.argmin((D_CENTERS - d_bg).abs()).item())
            bg_zt = min(N_Z, max(1, int(round(CLS_HEIGHT[bg_c] / 0.65)) + 1))
            vox_gt[bg_db, x, :bg_zt] = bg_c
            if fg_hit >= 2:
                fg_db = int(torch.argmin((D_CENTERS - fg_d_hit).abs()).item())
                fg_zt = min(N_Z, max(1, int(round(CLS_HEIGHT[fg_c_hit] / 0.65)) + 1))
                vox_gt[fg_db, x, :fg_zt] = fg_c_hit
    return p_gt, img_feat, sem_logits, is_mixed, fg_cls_map, bg_cls_map, d_fg_map, d_bg_map, vox_gt


def generate_temporal_scenes(n_scenes, seed):
    gen = torch.Generator().manual_seed(seed)
    proto_gen = torch.Generator().manual_seed(12345)
    c_feat = 24
    cls_proto = torch.randn(C_SEM, c_feat, generator=proto_gen) * 0.8

    out = {k: [] for k in (
        'p_gt_t', 'img_prev', 'img_t', 'sem_prev', 'sem_t', 'ego_d', 'ego_w',
        'is_mixed', 'fg_cls', 'bg_cls', 'd_fg', 'd_bg', 'vox_t', 'vox_next',
    )}
    for _ in range(n_scenes):
        bg_col_cls = [BG_CLASSES[int(torch.randint(0, len(BG_CLASSES), (), generator=gen))] for _ in range(W)]
        bg_col_d = torch.empty(W).uniform_(24.0, 44.0, generator=gen)
        n_obj = int(torch.randint(2, 5, (), generator=gen))
        obj_list = []
        for _ in range(n_obj):
            cf = FG_CLASSES[int(torch.randint(0, len(FG_CLASSES), (), generator=gen))]
            ww = float(torch.empty(()).uniform_(1.4, 3.0, generator=gen)) if cf == 4 else float(torch.empty(()).uniform_(0.6, 1.4, generator=gen))
            wc = float(torch.empty(()).uniform_(2.0, W - 3.0, generator=gen))
            ht = 1 if cf in (4, 7) else 2
            hb = 8 if cf in (4, 7, 6) else 9
            df = float(torch.empty(()).uniform_(8.0, 22.0, generator=gen))
            vd = float(torch.empty(()).uniform_(-1.2, 1.2, generator=gen)) if cf in (4, 6, 7) else 0.0
            vw = float(torch.empty(()).uniform_(-0.4, 0.4, generator=gen)) if cf in (4, 6, 7) else 0.0
            obj_list.append((wc - 0.5 * ww, wc + 0.5 * ww, ht, hb, df, cf, vd, vw))

        ego_d = float(torch.empty(()).uniform_(0.5, 2.0, generator=gen))  # forward motion (m / 0.5s)
        ego_w = float(torch.empty(()).uniform_(-0.4, 0.4, generator=gen))
        # Frame t-1 (objects & background shifted backwards in time)
        prev_objs = [(x0, x1, yt, yb, df, cf, -vd, -vw) for (x0, x1, yt, yb, df, cf, vd, vw) in obj_list]
        next_objs = obj_list
        _, img_p, sem_p, *_ = _render_frame(bg_col_cls, bg_col_d, prev_objs, -ego_d, -ego_w, cls_proto, gen, c_feat)
        pg_t, img_t, sem_t, mx, fc, bc, dfm, dbm, vt = _render_frame(
            bg_col_cls, bg_col_d, [(x0, x1, yt, yb, df, cf, 0.0, 0.0) for (x0, x1, yt, yb, df, cf, _, _) in obj_list],
            0.0, 0.0, cls_proto, gen, c_feat)
        *_, vn = _render_frame(bg_col_cls, bg_col_d, next_objs, ego_d, ego_w, cls_proto, gen, c_feat)

        out['p_gt_t'].append(pg_t); out['img_prev'].append(img_p); out['img_t'].append(img_t)
        out['sem_prev'].append(sem_p); out['sem_t'].append(sem_t)
        out['ego_d'].append(torch.tensor(ego_d)); out['ego_w'].append(torch.tensor(ego_w))
        out['is_mixed'].append(mx); out['fg_cls'].append(fc); out['bg_cls'].append(bc)
        out['d_fg'].append(dfm); out['d_bg'].append(dbm); out['vox_t'].append(vt); out['vox_next'].append(vn)
    return {k: torch.stack(v) for k, v in out.items()}


def _warp_bev_ego(bev, ego_d, ego_w):
    """Warp `[B, C, D, W]` BEV from frame t-1 to frame t using known ego motion."""
    b, c, d, w = bev.shape
    ys = torch.linspace(-1.0, 1.0, d, device=bev.device, dtype=bev.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=bev.device, dtype=bev.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    dd = ego_d.to(bev).view(b, 1, 1) * (2.0 / (D_MAX - D_MIN))
    dw = ego_w.to(bev).view(b, 1, 1) * (2.0 / max(w - 1, 1))
    grid = torch.stack((xx - dw, yy + dd), dim=-1)  # sample source at t-1
    return F.grid_sample(bev, grid, mode='bilinear', padding_mode='zeros', align_corners=True)


class TemporalJointModel(nn.Module):
    def __init__(self, mode, c_feat=24, mid_c=32, rank=2):
        super().__init__()
        self.mode = mode
        self.rank = rank
        self.enc = nn.Sequential(
            nn.Conv2d(c_feat, mid_c, 3, padding=1, bias=False), nn.BatchNorm2d(mid_c), nn.SiLU(),
            nn.Conv2d(mid_c, mid_c, 3, padding=1, bias=False), nn.BatchNorm2d(mid_c), nn.SiLU(),
        )
        self.depth_head = nn.Conv2d(mid_c, D_BINS, 1)
        if mode != 'M0_independent':
            self.cond = pv4.SemanticDepthConditioner(mid_c, C_SEM, D_BINS, prior_drop=0.0)
        if mode in ('M3_JSDL_single', 'M4_JSDL_TempBeliefRev'):
            self.u_net = nn.Conv2d(mid_c, rank * D_BINS, 1)
            self.v_net = nn.Conv2d(mid_c + C_SEM, rank * C_SEM, 1)
            nn.init.normal_(self.u_net.weight, std=0.02); nn.init.zeros_(self.u_net.bias)
            nn.init.normal_(self.v_net.weight, std=0.02); nn.init.zeros_(self.v_net.bias)
            self.scale = nn.Parameter(torch.tensor(2.0))
        if mode == 'M4_JSDL_TempBeliefRev':
            # Closed-loop Geo-Vis-Temporal Belief Revision gate (per BEV cell, compares t vs warped t-1)
            self.rev_gate = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
            nn.init.zeros_(self.rev_gate[-1].weight); nn.init.constant_(self.rev_gate[-1].bias, 1.5)
            # Lightweight visibility/geo prior from depth mass alone (100% semantic-free!)
            self.geo_head = nn.Conv2d(mid_c, C_SEM, 1)

        # Shared 3D occupancy readout (current t) and natural 4D extension head (t+1)
        self.occ_trunk = nn.Sequential(
            nn.Conv2d(C_SEM * (2 if mode == 'M4_JSDL_TempBeliefRev' else 1), 28, 3, padding=1, bias=False),
            nn.BatchNorm2d(28), nn.SiLU(),
        )
        self.occ_3d = nn.Conv2d(28, N_Z * 18, 1)
        self.occ_4d = nn.Conv2d(28 + C_SEM, N_Z * 18, 1)

    def _lift_one(self, img, sem):
        x = self.enc(img)
        q = F.softmax(sem.float(), dim=1)
        if self.mode == 'M0_independent':
            p_d = F.softmax(self.depth_head(x).float(), dim=1)
            return p_d, p_d.unsqueeze(2) * q.unsqueeze(1), x
        xg, q_u, c_u = self.cond.gate_features(x, sem)
        p_d = F.softmax(self.cond.modulate_depth(self.depth_head(xg), q_u, c_u).float(), dim=1)
        if self.mode == 'M1_sem_cond_depth':
            return p_d, p_d.unsqueeze(2) * q.unsqueeze(1), x
        if self.mode == 'M2_dir_split':
            assoc, _ = rc.directional_split(p_d, q)
            j = (p_d.unsqueeze(2) * q.unsqueeze(1) * (1.0 + assoc.rank.unsqueeze(2) * assoc.tilt.unsqueeze(1))).clamp_min(0.0)
            return p_d, j / j.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8), x
        b, _, h, w = x.shape
        u = torch.tanh(self.u_net(xg)).view(b, self.rank, D_BINS, h, w)
        v = torch.tanh(self.v_net(torch.cat((xg, q), dim=1))).view(b, self.rank, C_SEM, h, w)
        aff = torch.einsum('brdhw,brchw->bdchw', u, v) * self.scale
        q_cd = F.softmax(q.clamp_min(1e-6).log().unsqueeze(1) + aff, dim=2)
        return p_d, p_d.unsqueeze(2) * q_cd, x

    def forward(self, img_prev, sem_prev, img_t, sem_t, ego_d, ego_w):
        p_d_t, j_t, x_t = self._lift_one(img_t, sem_t)
        bev_t = j_t.sum(dim=3).permute(0, 2, 1, 3)  # [B, C, D, W]
        with torch.no_grad():
            _, j_p, _ = self._lift_one(img_prev, sem_prev)
            bev_p_w = _warp_bev_ego(j_p.sum(dim=3).permute(0, 2, 1, 3), ego_d, ego_w)

        if self.mode == 'M4_JSDL_TempBeliefRev':
            # Analytic semantic-temporal agreement & entropy cues per (d, w) BEV cell
            mt = bev_t.sum(dim=1, keepdim=True)
            mp = bev_p_w.sum(dim=1, keepdim=True)
            pt = bev_t / mt.clamp_min(1e-4)
            pp = bev_p_w / mp.clamp_min(1e-4)
            cos_tp = (pt * pp).sum(dim=1, keepdim=True) / (pt.norm(dim=1, keepdim=True) * pp.norm(dim=1, keepdim=True)).clamp_min(1e-4)
            l1_tp = (pt - pp).abs().sum(dim=1, keepdim=True)
            ent_t = -(pt * pt.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / np.log(C_SEM)
            mass_r = (mt / (mp + 0.05)).clamp(0.0, 2.0)
            g_rev = torch.sigmoid(self.rev_gate(torch.cat((cos_tp, l1_tp, ent_t, mass_r), dim=1)))
            # When current prior agrees with warped history -> trust g_rev ~ 1; when corrupted -> revise toward t-1!
            bev_rev = g_rev * bev_t + (1.0 - g_rev) * bev_p_w
            h_sp = self.occ_trunk(torch.cat((bev_rev, bev_p_w), dim=1))
        else:
            h_sp = self.occ_trunk(bev_t)

        b = bev_t.shape[0]
        l_3d = self.occ_3d(h_sp).view(b, N_Z, 18, D_BINS, W).permute(0, 3, 4, 1, 2)
        bev_flow = bev_t - bev_p_w
        l_4d = self.occ_4d(torch.cat((h_sp, bev_flow), dim=1)).view(b, N_Z, 18, D_BINS, W).permute(0, 3, 4, 1, 2)
        return p_d_t, j_t, l_3d, l_4d


def _corrupt_t_semantics(sem_t, fg_cls, mode, rng):
    out = sem_t.clone()
    if mode == 'clean':
        return out
    if mode == 'local_vru_miss':
        # Overwrite ped/moto/cone channels in mixed foreground patches with road (11)
        m = (fg_cls == 7) | (fg_cls == 6) | (fg_cls == 8)
        if bool(m.any().item()):
            si, yi, xi = m.nonzero(as_tuple=True)
            out[si, 7, yi, xi] = -6.0
            out[si, 6, yi, xi] = -6.0
            out[si, 8, yi, xi] = -6.0
            out[si, 11, yi, xi] = 4.0
    elif mode == 'global_sem_wrong':
        out = torch.roll(out, shifts=5, dims=1)
    return out


def _eval_mode(model, te, q_mode, device):
    model.eval()
    sem_t = _corrupt_t_semantics(te['sem_t'], te['fg_cls'], q_mode, None)
    with torch.no_grad():
        _, j_hat, l_3d, l_4d = model(
            te['img_prev'].to(device), te['sem_prev'].to(device),
            te['img_t'].to(device), sem_t.to(device),
            te['ego_d'].to(device), te['ego_w'].to(device),
        )
    jh = j_hat.cpu()
    pg = te['p_gt_t']
    mi = te['is_mixed'].nonzero(as_tuple=False)
    kl, fg_bg, bg_fg, mae = 0.0, 0.0, 0.0, 0.0
    for i in range(mi.shape[0]):
        si, y, x = int(mi[i, 0]), int(mi[i, 1]), int(mi[i, 2])
        p_g = pg[si, :, :, y, x]; p_g = p_g / p_g.sum().clamp_min(1e-8)
        p_h = jh[si, :, :, y, x].clamp_min(1e-7); p_h = p_h / p_h.sum()
        kl += float((p_g * (p_g.clamp_min(1e-7).log() - p_h.log())).sum().item())
        cf, cb = int(te['fg_cls'][si, y, x]), int(te['bg_cls'][si, y, x])
        df, db = float(te['d_fg'][si, y, x]), float(te['d_bg'][si, y, x])
        fb = (D_CENTERS - df).abs() <= 4.0
        bb = (D_CENTERS - db).abs() <= 4.0
        pf, pb = p_h[:, cf], p_h[:, cb]
        fg_bg += float((pf[bb].sum() / pf.sum().clamp_min(1e-8)).item())
        bg_fg += float((pb[fb].sum() / pb.sum().clamp_min(1e-8)).item())
        mae += abs(float((pf * D_CENTERS).sum().item() / pf.sum().clamp_min(1e-8).item()) - df)
    nm = max(int(mi.shape[0]), 1)

    def _iou(logits, gt):
        pr = logits.argmax(-1).cpu()
        vals = {}
        for cid in EVAL_CLASSES:
            inter = int(((pr == cid) & (gt == cid)).sum().item())
            union = int(((pr == cid) | (gt == cid)).sum().item())
            vals[CLS_NAMES[cid]] = 100.0 * inter / max(union, 1)
        return float(np.mean(list(vals.values()))), vals

    m3, i3 = _iou(l_3d, te['vox_t'])
    m4, _ = _iou(l_4d, te['vox_next'])
    return dict(kl=kl / nm, fg_bg=100 * fg_bg / nm, bg_fg=100 * bg_fg / nm, mae=mae / nm,
                m3=m3, m4=m4, ped=i3['ped'], moto=i3['moto'], car=i3['car'])


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    print(f'[v5-e2e] device={device} steps={args.steps}', flush=True)

    tr = generate_temporal_scenes(128, seed=303)
    te = generate_temporal_scenes(64, seed=404)
    occ_w = torch.ones(18, device=device)
    occ_w[17] = 0.08
    for cid in FG_CLASSES:
        occ_w[cid] = 2.5

    modes = ('M0_independent', 'M1_sem_cond_depth', 'M2_dir_split', 'M3_JSDL_single', 'M4_JSDL_TempBeliefRev')
    rows = []
    for mode in modes:
        res_by_q = {q: [] for q in ('clean', 'local_vru_miss', 'global_sem_wrong')}
        n_params = 0
        for sd in (0, 1, 2):
            torch.manual_seed(sd)
            model = TemporalJointModel(mode).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
            rng = torch.Generator().manual_seed(sd + 1234)
            model.train()
            for _ in range(args.steps):
                bi = torch.randperm(tr['img_t'].shape[0], generator=rng)[:16]
                st = tr['sem_t'][bi].clone()
                # Train M4 with realistic local/global corruptions on frame t (30% prob) so belief revision activates
                if mode == 'M4_JSDL_TempBeliefRev':
                    for j in range(st.shape[0]):
                        rv = float(torch.rand((), generator=rng).item())
                        if rv < 0.20:
                            sh = int(torch.randint(1, C_SEM, (), generator=rng).item())
                            st[j] = torch.roll(st[j], shifts=sh, dims=0)
                        elif rv < 0.35:
                            st[j, 7] = -6.0; st[j, 6] = -6.0; st[j, 8] = -6.0; st[j, 11] = 4.0
                p_d, _, l3, l4 = model(
                    tr['img_prev'][bi].to(device), tr['sem_prev'][bi].to(device),
                    tr['img_t'][bi].to(device), st.to(device),
                    tr['ego_d'][bi].to(device), tr['ego_w'][bi].to(device),
                )
                pg_marg = tr['p_gt_t'][bi].to(device).sum(dim=2)
                loss_d = -(pg_marg * p_d.clamp_min(1e-7).log()).sum(dim=1).mean()
                loss_3d = F.cross_entropy(l3.reshape(-1, 18), tr['vox_t'][bi].to(device).reshape(-1), weight=occ_w)
                loss_4d = F.cross_entropy(l4.reshape(-1, 18), tr['vox_next'][bi].to(device).reshape(-1), weight=occ_w)
                loss = loss_d + loss_3d + 0.5 * loss_4d
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            for q in res_by_q:
                res_by_q[q].append(_eval_mode(model, te, q, device))
        for q, rlist in res_by_q.items():
            avg = {k: float(np.mean([x[k] for x in rlist])) for k in rlist[0]}
            print(
                f'[v5-e2e] {q:16s} {mode:22s} p={n_params:6,}  KL={avg["kl"]:.3f}  '
                f'fg@bg={avg["fg_bg"]:5.1f}%  MAE={avg["mae"]:4.2f}m  '
                f'3D={avg["m3"]:5.2f}  4D={avg["m4"]:5.2f}  ped={avg["ped"]:5.2f}  moto={avg["moto"]:5.2f}  car={avg["car"]:5.2f}',
                flush=True,
            )
            rows.append([q, mode, n_params, f'{avg["kl"]:.4f}', f'{avg["fg_bg"]:.2f}', f'{avg["bg_fg"]:.2f}',
                         f'{avg["mae"]:.2f}', f'{avg["m3"]:.2f}', f'{avg["m4"]:.2f}',
                         f'{avg["ped"]:.2f}', f'{avg["moto"]:.2f}', f'{avg["car"]:.2f}'])

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['q_mode', 'model', 'params', 'mixed_kl', 'fg_at_bg_pct', 'bg_at_fg_pct',
                    'fg_depth_mae_m', 'occ_3d_miou', 'occ_4d_miou', 'ped', 'moto', 'car'])
        w.writerows(rows)
    print(f'[v5-e2e] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=260)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v5_e2e_temporal.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
