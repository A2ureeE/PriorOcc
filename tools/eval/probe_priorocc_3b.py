"""PriorOcc-3B Zero-Loophole Architectural Study (BatchNorm2d + Matched 72-ch Readout).

Eliminates EVERY possible fairness loophole:
  1. Standard fused BatchNorm2d(momentum=0.05) symmetrically across ALL models
     (zero tail-noise blowup, zero small-norm gradient starvation, matches real ResNet18+FPN).
  2. Exact same 72-ch readout bottleneck (Linear(72, 16*18)) on BOTH BEV2D-FPN AND PriorOcc-3B.
  3. Exact same 100-ch (ob36 + vert64) and 102-ch (+breg2) inputs, plus isolated 17-param
     2D-Prior Band Anchor control (bev2d_v100_anchor).
  4. BEV2D-FPN baselines are ~2.5x LARGER than PriorOcc-3B (~120k vs ~47k params!).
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


fair = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_fair_and_robust_3d.py'))))
s, probe, syn = fair.s, fair.probe, fair.syn
build_dataset = fair.build_dataset
TRAIN = fair.TRAIN
TEST = fair.TEST
CASES = fair.CASES
NY, NX, NZ = fair.NY, fair.NX, fair.NZ
STRIDE_S, STRIDE_X = fair.STRIDE_S, fair.STRIDE_X


def _make_phi_z(nz=NZ, z0=-1.0, z1=5.4,
                centers=(0.0, 1.1, 2.8), sigmas=(0.35, 0.65, 1.10)):
    dz = (z1 - z0) / nz
    z_k = torch.tensor([z0 + (k + 0.5) * dz for k in range(nz)], dtype=torch.float32)
    ctr = torch.tensor(centers, dtype=torch.float32)[None, :]
    sig = torch.tensor(sigmas, dtype=torch.float32)[None, :]
    phi = (-0.5 * ((z_k[:, None] - ctr) / sig).square()).softmax(dim=1)
    return phi


def _pack_grids(data, v_pad, breg, n_scenes):
    f_grid = data.features.view(n_scenes, NX + 2, NY + 2, 36)[:, 1:-1, 1:-1, :].permute(0, 3, 2, 1).contiguous()
    v_grid = v_pad.view(n_scenes, NX + 2, NY + 2, 64)[:, 1:-1, 1:-1, :].permute(0, 3, 2, 1).contiguous()
    b_grid = breg.contiguous() if breg is not None else None
    col = data.col
    si = torch.div(col, STRIDE_S, rounding_mode='floor')
    rem = col - si * STRIDE_S
    xp = torch.div(rem, STRIDE_X, rounding_mode='floor') - 1
    yp = (rem % STRIDE_X) - 1
    assert si.min() >= 0 and si.max() < n_scenes
    assert xp.min() >= 0 and xp.max() < NX
    assert yp.min() >= 0 and yp.max() < NY
    return f_grid, v_grid, b_grid, si, yp, xp


def _build_scene_class_pools(si, y_cls, n_scenes):
    class_w = torch.bincount(y_cls, minlength=18).float().sqrt()
    pools = []
    for sc in range(n_scenes):
        m_sc = (si == sc).nonzero(as_tuple=False).squeeze(-1)
        ys = y_cls.index_select(0, m_sc)
        pools.append({int(c): m_sc[ys == c] for c in ys.unique().tolist()})
    return pools, class_w


def _sample_batch_voxels(pools, scene_ids, n_samples, class_w, rng):
    buckets = {}
    for sc in scene_ids:
        for c, idx in pools[sc].items():
            buckets.setdefault(c, []).append(idx)
    w_mask = torch.zeros_like(class_w)
    cats = {}
    for c, lst in buckets.items():
        cat = lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)
        cats[c] = cat
        w_mask[c] = class_w[c]
    drawn_c = torch.multinomial(w_mask, n_samples, replacement=True, generator=rng)
    out = torch.empty(n_samples, dtype=torch.long)
    for c, cat in cats.items():
        m = (drawn_c == c).nonzero(as_tuple=False).squeeze(-1)
        if m.numel() > 0:
            sel = torch.randint(0, len(cat), (m.numel(),), generator=rng)
            out.index_copy_(0, m, cat.index_select(0, sel))
    return out


def _apply_prior_anchor(logits, vp, phi, prior_gain, z_flip=False):
    phi_u = phi.flip(dims=(0,)) if z_flip else phi
    b0 = vp[:, 47:64] if z_flip else vp[:, 13:30]
    b1 = vp[:, 30:47]
    b2 = vp[:, 13:30] if z_flip else vp[:, 47:64]
    sem_3b = torch.log1p(torch.stack((b0, b1, b2), dim=1) * 4.0)
    sem_z = torch.einsum('kb,mbc->mkc', phi_u, sem_3b)
    out = logits.clone()
    out[..., :17] = out[..., :17] + sem_z * prior_gain.view(1, 1, 17)
    return out


class ResBlock2D(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c, momentum=0.05),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c, momentum=0.05),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class BEV2DFPN(nn.Module):
    """Unfairly generous (~2.5x larger) 3-level pure-2D BEV FPN with matched 72-ch readout."""
    def __init__(self, in_mode='ob36', c=36, out_c=72, nz=NZ, num_classes=18,
                 use_prior_anchor=False):
        super().__init__()
        assert in_mode in ('ob36', 'v100', 'v102_g')
        self.in_mode = in_mode
        self.nz = nz
        self.num_classes = num_classes
        self.use_prior_anchor = use_prior_anchor
        in_ch = 36 if in_mode == 'ob36' else (100 if in_mode == 'v100' else 102)
        self.register_buffer('phi', _make_phi_z(nz=nz), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 1, bias=False),
            nn.BatchNorm2d(c, momentum=0.05),
            nn.SiLU(),
        )
        self.enc1 = ResBlock2D(c)
        self.enc2 = ResBlock2D(c)
        self.enc3 = ResBlock2D(c)
        self.fuse = nn.Sequential(
            nn.Conv2d(c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c, momentum=0.05),
            nn.SiLU(),
        )
        self.head = nn.Linear(out_c, nz * num_classes)
        if use_prior_anchor:
            self.prior_gain = nn.Parameter(torch.full((17,), 0.5))

    def encode_map(self, f_grid, v_grid=None, b_grid=None):
        if self.in_mode == 'ob36':
            x = f_grid
        elif self.in_mode == 'v100':
            x = torch.cat((f_grid, v_grid), dim=1)
        else:
            x = torch.cat((f_grid, v_grid, b_grid), dim=1)
        p1 = self.enc1(self.stem(x))
        p2 = self.enc2(F.avg_pool2d(p1, 2, ceil_mode=True))
        p3 = self.enc3(F.avg_pool2d(p2, 2, ceil_mode=True))
        u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + F.interpolate(u2, size=p1.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(u1)

    def decode_pillars(self, feat_map, v_grid, si, yp, xp, *, z_flip=False):
        logits = self.head(feat_map[si, :, yp, xp]).view(-1, self.nz, self.num_classes)
        if self.use_prior_anchor:
            vp = v_grid[si, :, yp, xp]
            logits = _apply_prior_anchor(logits, vp, self.phi, self.prior_gain, z_flip=z_flip)
        return logits

    def forward_gather(self, f_grid, v_grid, si, yp, xp, *, b_grid=None, z_flip=False):
        return self.decode_pillars(self.encode_map(f_grid, v_grid, b_grid), v_grid, si, yp, xp, z_flip=z_flip)


class BasisBlock(nn.Module):
    """Batched 2D spatial+channel conv across K=3 bands, per-band BN2d, zero-init BandMix."""
    def __init__(self, c, use_band_mix=True):
        super().__init__()
        self.use_band_mix = use_band_mix
        self.conv_sp = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn_sp = nn.BatchNorm2d(3 * c, momentum=0.05)
        self.conv_ch = nn.Conv2d(c, c, 1, bias=False)
        self.bn_ch = nn.BatchNorm2d(3 * c, momentum=0.05)
        if use_band_mix:
            self.band_w = nn.Parameter(torch.zeros(3, 3, c))

    def forward(self, x_b):
        b, k, c, h, w = x_b.shape
        h_sp = self.conv_sp(x_b.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        h_sp = F.silu(self.bn_sp(h_sp)).reshape(b, k, c, h, w)
        h_ch = self.conv_ch(h_sp.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        out = x_b + self.bn_ch(h_ch).reshape(b, k, c, h, w)
        if self.use_band_mix:
            out = out + torch.einsum('ijc,bjchw->bichw', self.band_w, h_sp)
        return F.silu(out)


class PriorOcc3B(nn.Module):
    """Native K=3 vertical-basis multi-scale PriorOcc (~47k params, matched 72-ch readout)."""
    def __init__(self, c=24, nz=NZ, num_classes=18,
                 use_band_mix=True, use_prior_anchor=True, native_ground=False):
        super().__init__()
        self.c = c
        self.nz = nz
        self.num_classes = num_classes
        self.use_prior_anchor = use_prior_anchor
        self.native_ground = native_ground
        self.register_buffer('phi', _make_phi_z(nz=nz), persistent=False)

        self.stem_ob = nn.Conv2d(36, c, 1, bias=False)
        self.stem_band = nn.Conv2d(24, c, 1, bias=False)
        if native_ground:
            self.stem_g = nn.Conv2d(2, c, 1, bias=False)
        self.band_emb = nn.Parameter(torch.zeros(1, 3, c, 1, 1))
        self.stem_bn = nn.BatchNorm2d(3 * c, momentum=0.05)

        self.enc1 = BasisBlock(c, use_band_mix=use_band_mix)
        self.enc2 = BasisBlock(c, use_band_mix=use_band_mix)
        self.enc3 = BasisBlock(c, use_band_mix=use_band_mix)
        self.fuse = BasisBlock(c, use_band_mix=use_band_mix)
        self.head = nn.Linear(3 * c, nz * num_classes)
        if use_prior_anchor:
            self.prior_gain = nn.Parameter(torch.full((17,), 0.5))

    def _pool(self, x_b):
        b, k, c, h, w = x_b.shape
        return F.avg_pool2d(x_b.reshape(b * k, c, h, w), 2, ceil_mode=True).reshape(b, k, c, (h + 1) // 2, (w + 1) // 2)

    def _up_add(self, lo, hi):
        b, k, c, h, w = lo.shape
        up = F.interpolate(hi.reshape(b * k, c, hi.shape[-2], hi.shape[-1]),
                           size=(h, w), mode='bilinear', align_corners=False)
        return lo + up.reshape(b, k, c, h, w)

    def encode_bands(self, f_grid, v_grid, *, b_grid=None, z_flip=False):
        b, _, ny, nx = f_grid.shape
        h_ob = self.stem_ob(f_grid).unsqueeze(1)
        b_list = []
        for bi in range(3):
            sb = (2 - bi) if z_flip else bi
            b_list.append(torch.cat((
                v_grid[:, 0:4],
                v_grid[:, 4 + sb:5 + sb],
                v_grid[:, 7 + sb:8 + sb],
                v_grid[:, 10 + sb:11 + sb],
                v_grid[:, 13 + 17 * sb:13 + 17 * (sb + 1)],
            ), dim=1))
        band_in = torch.stack(b_list, dim=1).reshape(b * 3, 24, ny, nx)
        h = h_ob + self.stem_band(band_in).reshape(b, 3, self.c, ny, nx) + self.band_emb
        if self.native_ground and b_grid is not None:
            hg = self.stem_g(b_grid)
            h = h.clone()
            h[:, 0] = h[:, 0] + hg
        x = F.silu(self.stem_bn(h.reshape(b, 3 * self.c, ny, nx))).reshape(b, 3, self.c, ny, nx)
        p1 = self.enc1(x)
        p2 = self.enc2(self._pool(p1))
        p3 = self.enc3(self._pool(p2))
        u2 = self._up_add(p2, p3)
        u1 = self._up_add(p1, u2)
        return self.fuse(u1)

    def decode_pillars(self, hb, v_grid, si, yp, xp, *, z_flip=False):
        hp = hb[si, :, :, yp, xp]
        logits = self.head(hp.reshape(hp.shape[0], -1)).view(-1, self.nz, self.num_classes)
        if self.use_prior_anchor:
            vp = v_grid[si, :, yp, xp]
            logits = _apply_prior_anchor(logits, vp, self.phi, self.prior_gain, z_flip=z_flip)
        return logits

    def forward_gather(self, f_grid, v_grid, si, yp, xp, *, b_grid=None, z_flip=False):
        return self.decode_pillars(self.encode_bands(f_grid, v_grid, b_grid=b_grid, z_flip=z_flip),
                                   v_grid, si, yp, xp, z_flip=z_flip)


def _nparams(m):
    return sum(p.numel() for p in m.parameters())


def _build_model(name):
    if name == 'bev2d_fpn':
        return BEV2DFPN(in_mode='ob36', c=36, out_c=72, use_prior_anchor=False)
    if name == 'bev2d_v100_max':
        return BEV2DFPN(in_mode='v100', c=36, out_c=72, use_prior_anchor=False)
    if name == 'bev2d_v100_anchor':
        return BEV2DFPN(in_mode='v100', c=36, out_c=72, use_prior_anchor=True)
    if name == 'bev2d_v102_g_max':
        return BEV2DFPN(in_mode='v102_g', c=36, out_c=72, use_prior_anchor=False)
    if name == 'priorocc_3b':
        return PriorOcc3B(c=24, use_band_mix=True, use_prior_anchor=True, native_ground=False)
    if name == 'priorocc_3b_nobandmix':
        return PriorOcc3B(c=24, use_band_mix=False, use_prior_anchor=True, native_ground=False)
    if name == 'priorocc_3b_noanchor':
        return PriorOcc3B(c=24, use_band_mix=True, use_prior_anchor=False, native_ground=False)
    if name == 'priorocc_3b_g_native':
        return PriorOcc3B(c=24, use_band_mix=True, use_prior_anchor=True, native_ground=True)
    raise ValueError(name)


def _adamw_step(params, moments, step, lr, wd=1e-4, beta1=0.9, beta2=0.999, eps=1e-8):
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    with torch.no_grad():
        for p, (m, v) in zip(params, moments):
            if p.grad is None:
                continue
            g = p.grad
            if wd and p.ndim >= 2:
                p.mul_(1.0 - lr * wd)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(eps), value=-lr)


def fit_model(name, f_grid, v_grid, b_grid, si, yp, xp, z_idx, y_cls, pools, class_w,
              seed, steps, batch_sc=4, n_vox=2048):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1009)
    net = _build_model(name)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_scenes = f_grid.shape[0]
    net.train()
    for step in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        sc_ids = torch.randperm(n_scenes, generator=rng)[:min(batch_sc, n_scenes)].tolist()
        loc_map = {sc: li for li, sc in enumerate(sc_ids)}
        v_idx = _sample_batch_voxels(pools, sc_ids, n_vox, class_w, rng)
        s_glob = si.index_select(0, v_idx)
        s_loc = torch.tensor([loc_map[int(x)] for x in s_glob.tolist()], dtype=torch.long)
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

        bg_b = b_grid[sc_ids] if (b_grid is not None and name in ('bev2d_v102_g_max', 'priorocc_3b_g_native')) else None
        logits_u = net.forward_gather(f_grid[sc_ids], v_grid[sc_ids], u_sl, u_yp, u_xp, b_grid=bg_b)
        loss = F.cross_entropy(logits_u[inv, z_b], y_b)
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_model(name, net, f_grid, v_grid, b_grid, si, yp, xp, z_idx,
                  *, chunk_sc=16, v_override=None, z_flip=False):
    vg = v_grid if v_override is None else v_override
    n_scenes = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    for st in range(0, n_scenes, chunk_sc):
        en = min(n_scenes, st + chunk_sc)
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

        bg_c = b_grid[st:en] if (b_grid is not None and name in ('bev2d_v102_g_max', 'priorocc_3b_g_native')) else None
        if isinstance(net, BEV2DFPN):
            fmap = net.encode_map(f_grid[st:en], vg[st:en], bg_c)
            raw_u = net.decode_pillars(fmap, vg[st:en], u_sl, u_yp, u_xp, z_flip=z_flip)
        else:
            hb = net.encode_bands(f_grid[st:en], vg[st:en], b_grid=bg_c, z_flip=z_flip)
            raw_u = net.decode_pillars(hb, vg[st:en], u_sl, u_yp, u_xp, z_flip=z_flip)
        preds.index_copy_(0, idx, raw_u[inv, zl].argmax(dim=-1))
    return preds


@torch.no_grad()
def bench_200x200():
    f = torch.randn(1, 36, 200, 200)
    v = torch.randn(1, 64, 200, 200)
    si = torch.zeros(22000, dtype=torch.long)
    yp = torch.randint(0, 200, (22000,))
    xp = torch.randint(0, 200, (22000,))
    for name in ('bev2d_fpn', 'bev2d_v100_max', 'priorocc_3b'):
        net = _build_model(name).eval()
        for _ in range(2):
            _ = net.forward_gather(f, v, si, yp, xp)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            _ = net.forward_gather(f, v, si, yp, xp)
            ts.append((time.perf_counter_ns() - t0) * 1e-6)
        print(f'[bench200] {name:18s} params={_nparams(net):7,}  200x200x16_med={float(np.median(ts)):6.2f} ms (55% active gather)', flush=True)


def run(args):
    t0 = time.perf_counter()
    model_names = (
        'bev2d_fpn', 'bev2d_v100_max', 'bev2d_v100_anchor', 'bev2d_v102_g_max',
        'priorocc_3b', 'priorocc_3b_nobandmix', 'priorocc_3b_noanchor', 'priorocc_3b_g_native',
    )
    print('[3b-bn] EXACT TOTAL PARAMS:', flush=True)
    for mn in model_names:
        net = _build_model(mn)
        print(f'  {mn:26s} TOTAL={_nparams(net):7,}', flush=True)

    train_ids = TRAIN
    test_ids = range(416000, 416016) if args.quick else TEST
    cases = ('bend', 'yaw') if args.quick else CASES
    seeds = (0,) if args.quick else (0, 1, 2)
    steps = args.steps

    bench_200x200()

    tr_data, tr_v, tr_b = build_dataset(train_ids, 'train', include_bregman=True, q_mode='clean')
    f_tr, v_tr, b_tr, si_tr, yp_tr, xp_tr = _pack_grids(tr_data, tr_v, tr_b, len(train_ids))
    z_tr, y_tr = tr_data.target[:, 0], tr_data.target[:, 1]
    pools, class_w = _build_scene_class_pools(si_tr, y_tr, len(train_ids))
    print(f'[3b-bn] Sampler counts.sqrt() empty frac = {100.0 * class_w[17] / class_w.sum():.1f}%', flush=True)
    del tr_data, tr_v, tr_b

    trained = {mn: [] for mn in model_names}
    for mn in model_names:
        tm = time.perf_counter()
        for k in seeds:
            trained[mn].append(fit_model(mn, f_tr, v_tr, b_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, class_w, k, steps))
        print(f'[3b-bn] Fitted {mn:26s} ({len(seeds)} seeds x {steps} steps) in {time.perf_counter()-tm:.1f}s', flush=True)
    del f_tr, v_tr, b_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools

    eval_names = (*model_names, 'p3b_zero', 'p3b_swap', 'p3b_zflip')
    results = {n: {} for n in eval_names}
    anchors = {n: {} for n in eval_names}

    for case in cases:
        te_d, te_v, te_b = build_dataset(test_ids, case, include_bregman=(case != 'yaw'), q_mode='clean')
        f_te, v_te, b_te, si_te, yp_te, xp_te = _pack_grids(te_d, te_v, te_b, len(test_ids))
        z_te = te_d.target[:, 0]
        v_sw = v_te.roll(shifts=1, dims=0)
        for mn in eval_names:
            if mn in ('bev2d_v102_g_max', 'priorocc_3b_g_native') and b_te is None:
                continue
            preds = []
            for ki in range(len(seeds)):
                if mn == 'p3b_zero':
                    p = predict_model('priorocc_3b', trained['priorocc_3b'][ki], f_te, v_te, b_te, si_te, yp_te, xp_te, z_te, v_override=torch.zeros_like(v_te))
                elif mn == 'p3b_swap':
                    p = predict_model('priorocc_3b', trained['priorocc_3b'][ki], f_te, v_te, b_te, si_te, yp_te, xp_te, z_te, v_override=v_sw)
                elif mn == 'p3b_zflip':
                    p = predict_model('priorocc_3b', trained['priorocc_3b'][ki], f_te, v_te, b_te, si_te, yp_te, xp_te, z_te, z_flip=True)
                else:
                    p = predict_model(mn, trained[mn][ki], f_te, v_te, b_te, si_te, yp_te, xp_te, z_te)
                preds.append(p)
            res = syn.eval_pack(te_d, preds, len(test_ids), case, anchors[mn], None)
            results[mn].update(res)
            sc = s.metrics(res[case].sum(1))
            print(f'[3b-bn] {case:10s} {mn:24s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
                  f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f}', flush=True)
        del te_d, te_v, te_b, f_te, v_te, b_te

    rob_modes = ('pos_jitter', 'class_confuse') if args.quick else ('clean', 'pos_jitter', 'class_confuse', 'vru_drop', 'combined_hard')
    rob_models = ('bev2d_fpn', 'bev2d_v100_max', 'bev2d_v100_anchor', 'priorocc_3b_nobandmix', 'priorocc_3b_noanchor', 'priorocc_3b')
    print(f'\n=== Noisy 2D Semantic Prior Robustness (bend, NO ground cues, modes={rob_modes}) ===', flush=True)
    rob_rows = []
    for q_mode in rob_modes:
        te_d, te_v, _ = build_dataset(test_ids, 'bend', include_bregman=False, q_mode=q_mode)
        f_te, v_te, _, si_te, yp_te, xp_te = _pack_grids(te_d, te_v, None, len(test_ids))
        z_te = te_d.target[:, 0]
        hists = {}
        for mn in rob_models:
            plist = [predict_model(mn, trained[mn][ki], f_te, v_te, None, si_te, yp_te, xp_te, z_te)
                     for ki in range(len(seeds))]
            h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in plist])
            hists[mn] = h
            sc = s.metrics(h.sum(1))
            print(f'[3b-rob] {q_mode:14s} {mn:24s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                  f'road={sc["road"].mean():.2f} ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'car={sc["car"].mean():.2f} wall={sc["wall"].mean():.2f}', flush=True)
        if not args.quick:
            for ref, alt in (('bev2d_fpn', 'priorocc_3b'), ('bev2d_v100_max', 'priorocc_3b'),
                             ('bev2d_v100_anchor', 'priorocc_3b'),
                             ('priorocc_3b_nobandmix', 'priorocc_3b'),
                             ('priorocc_3b_noanchor', 'priorocc_3b')):
                st = s.paired_metrics(hists[ref], hists[alt])
                for metric in ('miou', 'geometry', 'pedestrian', 'motorcycle', 'car', 'wall'):
                    v = st[metric]
                    rob_rows.append([q_mode, ref, alt, metric,
                                     f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                     f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}'])
        del te_d, te_v, f_te, v_te

    if not args.quick:
        pairs = [
            ('bev2d_fpn', 'bev2d_v100_max'),
            ('bev2d_v100_max', 'bev2d_v100_anchor'),
            ('bev2d_fpn', 'priorocc_3b'),
            ('bev2d_v100_max', 'priorocc_3b'),
            ('bev2d_v100_anchor', 'priorocc_3b'),
            ('bev2d_v102_g_max', 'priorocc_3b_g_native'),
            ('priorocc_3b_nobandmix', 'priorocc_3b'),
            ('priorocc_3b_noanchor', 'priorocc_3b'),
            ('priorocc_3b', 'priorocc_3b_g_native'),
            ('p3b_zero', 'priorocc_3b'),
            ('p3b_swap', 'priorocc_3b'),
            ('p3b_zflip', 'priorocc_3b'),
        ]
        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after',
                        'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
            for case in cases:
                for ref, alt in pairs:
                    if case not in results[ref] or case not in results[alt]:
                        continue
                    st = s.paired_metrics(results[ref][case], results[alt][case])
                    for metric in ('miou', 'geometry', 'recall', 'precision', 'road', 'sidewalk',
                                   'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'barrier'):
                        if metric not in st or st[metric]['interval'] is None:
                            continue
                        v = st[metric]
                        w.writerow([case, ref, alt, metric,
                                    f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                    f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                    *[f'{x:.5f}' for x in v['seeds']]])
        with args.rob_csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['q_mode', 'reference', 'candidate', 'metric', 'before', 'after', 'delta', 'low95', 'high95'])
            w.writerows(rob_rows)

    print(f'[3b-bn] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_3b_3d_confirm.csv'))
    ap.add_argument('--rob-csv', type=Path, default=Path('experiment_reports/priorocc_3b_robustness_3d.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
