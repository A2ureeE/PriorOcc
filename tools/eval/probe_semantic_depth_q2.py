"""Q2 Benchmark: SemanticDepthConditioner vs depth_only, legacy_sgdm, legacy_sdp.

Tests Question 2 ("Where should objects appear in 3D?") under realistic camera frustum
geometry (H=16, W=44, D=44 matching 1/16 nuScenes frustum, C_vis=64, C_sem=17):
  - Ground plane (road=11, sidewalk=13, terrain=14) follows perspective depth d(v) ~ h_cam / tan(pitch(v))
  - Cars/trucks/pedestrians/walls occupy realistic depth & vertical row ranges with visual ambiguity
  - Compares on BOTH clean 2D semantic priors AND noisy/30%-wrong 2D semantic priors:
      1. depth_only:           pure visual depth head (no 2D semantic prior)
      2. legacy_sgdm:          global-avg-pooled SE gating (SemanticGatingModule style)
      3. legacy_sdp:           position-blind per-class log-prior table[C, D] (SemanticDepthPrior style)
      4. sem_depth_cond:       confidence-gated spatial semantic FiLM + ray-elevation basis [1, v, v^2] x table[C, 3, D]
      5. sem_depth_cond_pdrop: same as #4 trained with 15% PriorDrop perturbation!
"""
import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


H, W, D = 16, 44, 44
C_VIS, C_SEM = 64, 17
D_MIN, D_MAX = 1.0, 45.0
D_STEP = (D_MAX - D_MIN) / D
ROAD, WALK, TERRAIN = 11, 13, 14
PED, BIKE, MOTO, CAR, TRUCK, WALL = 7, 2, 6, 4, 10, 15
GROUND_CLS = (ROAD, WALK, TERRAIN)
VRU_CLS = (BIKE, MOTO, PED)


def make_synthetic_frustum(n_samples, seed):
    """Generate realistic multi-class frustum with perspective ground + ambiguous foreground."""
    rng = torch.Generator().manual_seed(seed)
    vis = torch.zeros(n_samples, C_VIS, H, W)
    q_clean = torch.full((n_samples, C_SEM, H, W), 0.01 / C_SEM)
    cls_map = torch.full((n_samples, H, W), WALL, dtype=torch.long)
    depth_m = torch.full((n_samples, H, W), 28.0)

    # Row pitch: top row (v=0) looks slightly up/horizon, bottom row (v=15) looks steeply down
    v_norm = torch.linspace(-1.0, 1.0, H)  # -1 top, +1 bottom
    pitch_down = torch.linspace(0.04, 0.42, H)  # radians below horizon
    d_ground = (1.55 / torch.tan(pitch_down)).clamp(D_MIN + 0.5, D_MAX - 1.0)  # [H]

    # Prototype visual signatures per class (intentionally overlapping to force semantic+visual synergy!)
    proto_rng = torch.Generator().manual_seed(12345)
    protos = F.normalize(torch.randn(C_SEM, C_VIS, generator=proto_rng), dim=-1)
    # Weak texture-only depth cue (noisy, insufficient alone on ambiguous surfaces)
    d_proj = F.normalize(torch.randn(C_VIS, generator=proto_rng), dim=0)

    for i in range(n_samples):
        # Background wall above horizon (rows 0..4), ground below (rows 5..15)
        for v in range(H):
            if v < 5:
                c = WALL
                d = 32.0 + 4.0 * float(torch.rand((), generator=rng).item())
            else:
                # Road center, sidewalk left/right edges
                c = ROAD
                d = float(d_ground[v].item())
            cls_map[i, v, :] = c
            depth_m[i, v, :] = d
        # Sidewalk margins
        sw = int(torch.randint(4, 10, (), generator=rng).item())
        cls_map[i, 5:, :sw] = WALK
        cls_map[i, 5:, W - sw:] = WALK
        cls_map[i, 5:, W - sw:W - sw + 1] = TERRAIN

        # Place 5..9 objects (cars, trucks, pedestrians, bikes, motos) at random depths
        n_obj = int(torch.randint(5, 10, (), generator=rng).item())
        obj_choices = [CAR, CAR, TRUCK, PED, PED, BIKE, MOTO]
        for _ in range(n_obj):
            c = obj_choices[int(torch.randint(0, len(obj_choices), (), generator=rng).item())]
            if c in (PED, BIKE, MOTO):
                bh, bw = int(torch.randint(3, 6, (), generator=rng).item()), int(torch.randint(1, 3, (), generator=rng).item())
                d_obj = 6.0 + 20.0 * float(torch.rand((), generator=rng).item())
            elif c == TRUCK:
                bh, bw = int(torch.randint(5, 8, (), generator=rng).item()), int(torch.randint(4, 8, (), generator=rng).item())
                d_obj = 10.0 + 24.0 * float(torch.rand((), generator=rng).item())
            else:
                bh, bw = int(torch.randint(3, 6, (), generator=rng).item()), int(torch.randint(3, 6, (), generator=rng).item())
                d_obj = 7.0 + 26.0 * float(torch.rand((), generator=rng).item())
            # Bottom of object touches roughly its perspective ground row
            v_bot = int(min(H - 1, max(6, (1.55 / d_obj - 0.04) / (0.42 - 0.04) * (H - 1))))
            v_top = max(0, v_bot - bh)
            u0 = int(torch.randint(0, W - bw, (), generator=rng).item())
            cls_map[i, v_top:v_bot + 1, u0:u0 + bw] = c
            depth_m[i, v_top:v_bot + 1, u0:u0 + bw] = d_obj

        # Small depth jitter (lidar/object shape variation)
        depth_m[i] = (depth_m[i] + 0.5 * torch.randn(H, W, generator=rng)).clamp(D_MIN + 0.1, D_MAX - 0.1)

        # Build visual feature map: class prototype + weak continuous depth signal + heavy realistic noise
        # (So visual alone gets moderate depth, while combining with class+elevation gets sharp depth!)
        p_map = protos[cls_map[i]].permute(2, 0, 1)  # [C_VIS, H, W]
        dn = ((depth_m[i] - D_MIN) / (D_MAX - D_MIN) - 0.5)[None]  # [1, H, W]
        # Only 35% of visual signal carries depth; texture ambiguity is high!
        vis[i] = 0.65 * p_map + 0.55 * d_proj[:, None, None] * dn + 0.65 * torch.randn(C_VIS, H, W, generator=rng)

        # Build clean 2D semantic logits/probs (high confidence ~0.88 on correct class)
        oh = F.one_hot(cls_map[i], C_SEM).permute(2, 0, 1).float()
        q_clean[i] = (oh * 0.88 + 0.12 / C_SEM)

    # Discretize depth bins (soft Gaussian target around exact bin for realistic BCE)
    bin_idx = ((depth_m - D_MIN) / D_STEP).clamp(0.0, D - 1.001)
    bin_c = torch.arange(D, dtype=torch.float32)[None, :, None, None]
    target = (-0.5 * (bin_c - bin_idx[:, None]).square() / 0.85).softmax(dim=1)
    # Also exact hard bin for accuracy
    bin_gt = bin_idx.long()
    return vis, q_clean, depth_m, target, bin_gt, cls_map, v_norm


def corrupt_priors(q_clean, seed, wrong_frac=0.30):
    """30% pixels receive wrong class label + softened/noisy confidence."""
    rng = torch.Generator().manual_seed(seed)
    n = q_clean.shape[0]
    q_noisy = q_clean.clone()
    wrong_mask = torch.rand(n, 1, H, W, generator=rng) < wrong_frac
    rand_cls = torch.randint(0, C_SEM, (n, H, W), generator=rng)
    q_rand = F.one_hot(rand_cls, C_SEM).permute(0, 3, 1, 2).float() * 0.72 + 0.28 / C_SEM
    q_noisy = torch.where(wrong_mask, q_rand, q_noisy)
    # Slight entropy noise everywhere
    noise = torch.rand(q_noisy.shape, generator=rng) * 0.08
    q_noisy = (q_noisy + noise) / (q_noisy + noise).sum(dim=1, keepdim=True)
    return q_noisy


class BaseDepthBackbone(nn.Module):
    def __init__(self, c=C_VIS, d=D):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU(),
        )
        self.head = nn.Conv2d(c, d, 1)


class DepthOnlyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = BaseDepthBackbone()

    def forward(self, vis, _q):
        return self.b.head(self.b.net(vis))


class LegacySGDMHead(nn.Module):
    """Matches SemanticGatingModule: global-avg-pooled SE channel gating."""
    def __init__(self, c=C_VIS, sem_c=C_SEM, reduction=4):
        super().__init__()
        self.sem_proj = nn.Sequential(nn.Conv2d(sem_c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        mid = max(c // reduction, 16)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, mid, 1), nn.ReLU(),
            nn.Conv2d(mid, c, 1), nn.Sigmoid(),
        )
        self.b = BaseDepthBackbone()

    def forward(self, vis, q):
        fg = q[:, :11].sum(dim=1, keepdim=True)
        sf = self.sem_proj(q)
        attn = self.se(torch.cat((vis, sf), dim=1))
        gated = vis * (1.0 + fg * attn)
        return self.b.head(self.b.net(gated))


class LegacySDPHead(nn.Module):
    """Matches SemanticDepthPrior: position-blind per-class log-prior table[C, D]."""
    def __init__(self, sem_c=C_SEM, d=D):
        super().__init__()
        self.b = BaseDepthBackbone()
        self.table = nn.Parameter(torch.zeros(sem_c, d))

    def forward(self, vis, q):
        logits = self.b.head(self.b.net(vis))
        cls_d = self.table.softmax(dim=1)
        prior = torch.einsum('bchw,cd->bdhw', q, cls_d)
        return logits + torch.log(prior + 1e-6).clamp_min(-10.0)


class SemanticDepthConditionerHead(nn.Module):
    """Q2 Upgrade: Confidence-Gated Spatial Semantic FiLM + Ray-Elevation Semantic Depth Residual."""
    def __init__(self, c=C_VIS, sem_c=C_SEM, d=D, h=H):
        super().__init__()
        self.b = BaseDepthBackbone()
        # Spatial pixel-wise FiLM conditioned on semantic probs + entropy confidence (zero-init!)
        self.film = nn.Conv2d(sem_c + 1, c * 2, 1, bias=True)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        # Ray-elevation basis [1, v_norm, v_norm^2] x per-class residual depth table [C, 3, D]
        vn = torch.linspace(-1.0, 1.0, h)
        basis = torch.stack((torch.ones_like(vn), vn, vn.square()), dim=1)  # [H, 3]
        self.register_buffer('v_basis', basis, persistent=False)
        self.elev_table = nn.Parameter(torch.zeros(sem_c, 3, d))
        self.log_norm = math.log(sem_c)

    def _conf(self, q):
        ent = -(q.clamp_min(1e-7) * q.clamp_min(1e-7).log()).sum(dim=1, keepdim=True)
        return (1.0 - ent / self.log_norm).clamp(0.0, 1.0)

    def forward(self, vis, q):
        c_sem = self._conf(q)  # [B, 1, H, W]
        gamma, beta = self.film(torch.cat((q, c_sem), dim=1)).chunk(2, dim=1)
        # Confidence-gated pixel-wise FiLM (identity at init AND gracefully reverts when c_sem->0!)
        gated = vis * (1.0 + c_sem * torch.tanh(gamma)) + c_sem * beta
        logits = self.b.head(self.b.net(gated))
        # Elevation-aware per-class depth residual modulated by confidence
        # elev_table[c, k, d] * v_basis[h, k] -> [C, H, D]
        res_chd = torch.einsum('ckd,hk->chd', self.elev_table, self.v_basis)
        prior_res = torch.einsum('bchw,chd->bdhw', q * c_sem, res_chd)
        return logits + prior_res


def _adamw(params, moments, step, lr, wd=1e-4, b1=0.9, b2=0.999, eps=1e-8):
    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
    with torch.no_grad():
        for p, (m, v) in zip(params, moments):
            if p.grad is None:
                continue
            if wd and p.ndim >= 2:
                p.mul_(1.0 - lr * wd)
            m.mul_(b1).add_(p.grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
            p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(eps), value=-lr)


def train_head(model, tr_data, steps=220, batch=16, p_drop=0.0, seed=0):
    vis, q, _, target, _, _, _ = tr_data
    rng = torch.Generator().manual_seed(seed + 909)
    aug_rng = torch.Generator().manual_seed(seed + 808)
    params = list(model.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n = vis.shape[0]
    model.train()
    for st in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (4e-3 - 3e-4) * (1.0 + math.cos(math.pi * (st - 1) / steps))
        idx = torch.randint(0, n, (batch,), generator=rng)
        vb = vis[idx]
        qb = q[idx]
        if p_drop > 0.0:
            qb = qb.clone()
            for bi in range(batch):
                if float(torch.rand((), generator=aug_rng).item()) < p_drop:
                    if float(torch.rand((), generator=aug_rng).item()) < 0.7:
                        wm = torch.rand(1, H, W, generator=aug_rng) < 0.35
                        rc = torch.randint(0, C_SEM, (H, W), generator=aug_rng)
                        qr = F.one_hot(rc, C_SEM).permute(2, 0, 1).float() * 0.72 + 0.28 / C_SEM
                        qb[bi] = torch.where(wm, qr, qb[bi])
                    else:
                        qb[bi].fill_(1.0 / C_SEM)
        tb = target[idx]
        logits = model(vb, qb)
        logp = F.log_softmax(logits, dim=1)
        loss = -(tb * logp).sum(dim=1).mean()
        for p in params:
            p.grad = None
        loss.backward()
        _adamw(params, moments, st, lr)
    return model.eval()


@torch.no_grad()
def eval_head(model, vis, q_in, depth_m, target, bin_gt, cls_map):
    logits = model(vis, q_in)
    prob = logits.softmax(dim=1)
    logp = F.log_softmax(logits, dim=1)
    bce = float((-(target * logp).sum(dim=1).mean()).item())
    d_bins = (torch.arange(D, dtype=torch.float32) + 0.5) * D_STEP + D_MIN
    d_pred = (prob * d_bins[None, :, None, None]).sum(dim=1)
    abs_err = (d_pred - depth_m).abs()
    w1 = ((prob.argmax(dim=1) - bin_gt).abs() <= 1).float() * 100.0
    g_mask = (cls_map == ROAD) | (cls_map == WALK) | (cls_map == TERRAIN)
    v_mask = (cls_map == PED) | (cls_map == BIKE) | (cls_map == MOTO)
    return (
        bce,
        float(abs_err.mean().item()),
        float(w1.mean().item()),
        float(abs_err[g_mask].mean().item()) if g_mask.any() else float('nan'),
        float(abs_err[v_mask].mean().item()) if v_mask.any() else float('nan'),
    )


@torch.no_grad()
def bench_6cam(model):
    v = torch.randn(6, C_VIS, H, W)
    q = torch.randn(6, C_SEM, H, W).softmax(dim=1)
    for _ in range(5):
        _ = model(v, q)
    ts = []
    for _ in range(25):
        t0 = time.perf_counter_ns()
        _ = model(v, q)
        ts.append((time.perf_counter_ns() - t0) * 1e-6)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=220)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/semantic_depth_q2.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    tr = make_synthetic_frustum(192, seed=101)
    te_vis, te_q_clean, te_d, te_t, te_b, te_c, _ = make_synthetic_frustum(96, seed=202)
    te_q_noisy = corrupt_priors(te_q_clean, seed=303, wrong_frac=0.30)

    specs = [
        ('depth_only',           0.0,  DepthOnlyHead),
        ('legacy_sgdm',          0.0,  LegacySGDMHead),
        ('legacy_sdp',           0.0,  LegacySDPHead),
        ('sem_depth_cond',       0.0,  SemanticDepthConditionerHead),
        ('sem_depth_cond_pdrop', 0.15, SemanticDepthConditionerHead),
    ]
    base_params = sum(p.numel() for p in DepthOnlyHead().parameters())
    rows = []
    for name, pd, cls in specs:
        torch.manual_seed(0)
        m = cls()
        np_tot = sum(p.numel() for p in m.parameters())
        ms = bench_6cam(m)
        train_head(m, tr, steps=args.steps, p_drop=pd, seed=0)
        c_res = eval_head(m, te_vis, te_q_clean, te_d, te_t, te_b, te_c)
        n_res = eval_head(m, te_vis, te_q_noisy, te_d, te_t, te_b, te_c)
        print(f'[q2] {name:21s} +params={np_tot-base_params:6,} 6cam={ms:5.2f}ms | '
              f'CLEAN err={c_res[1]:.3f}m w1={c_res[2]:5.1f}% (g={c_res[3]:.2f} v={c_res[4]:.2f}) | '
              f'NOISY30 err={n_res[1]:.3f}m w1={n_res[2]:5.1f}% (g={n_res[3]:.2f} v={n_res[4]:.2f})', flush=True)
        for mode, res in (('clean', c_res), ('noisy30', n_res)):
            rows.append([name, mode, np_tot, np_tot - base_params, f'{ms:.3f}',
                         f'{res[0]:.4f}', f'{res[1]:.4f}', f'{res[2]:.2f}', f'{res[3]:.4f}', f'{res[4]:.4f}'])

    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['method', 'prior_mode', 'params', 'param_overhead', 'cam6_ms',
                    'depth_ce', 'abs_err_m', 'acc_w1_pct', 'ground_err_m', 'vru_err_m'])
        w.writerows(rows)
    print(f'[q2] DONE in {time.perf_counter()-t0:.1f}s -> {args.csv}', flush=True)


if __name__ == '__main__':
    main()
