"""PriorOcc-3B: Experimental Warm-Start Multi-Scale K=3 Residual Decoder.

NOTE (honest design alignment):
  - In `PriorOcc4DNext`, this module currently acts as an **experimental warm-start
    residual decoder** (`logits = occ_head(bev) + delta`), keeping the pretrained
    `occ_head` intact for `ep10` Phase-2 weight inheritance and zero-init stability.
  - It uses a **flat `3*c -> NZ*num_classes` output conv** plus a **17-param
    Phi_sharp 2D-Prior Band Logit Anchor** (NOT a shared continuous-Z classifier).
  - Ground refinement is kept **STRICTLY class-isolated** via `DecoupledGroundResidual2D`
    (`ground_res_head=True` -> exact 0 non-ground voxels altered), so `use_ground`
    defaults to `False` to prevent strong `road` semantics from swallowing small VRUs.
  - Default `c=24` (~55k params) matches `FactorizedRayHead2D` (`53,072` params).
"""
import torch
from torch import nn
import torch.nn.functional as F


def make_sharp_ground_phi(nz=16, z_range=(-1.0, 5.4),
                          centers=(0.0, 1.1, 2.8), sigmas=(0.35, 0.65, 1.10)):
    """Asymmetric sharp-ground partition-of-unity vertical basis Phi_sharp[NZ, 3]."""
    z0, z1 = z_range
    dz = (z1 - z0) / max(nz, 1)
    z_k = torch.tensor([z0 + (k + 0.5) * dz for k in range(nz)], dtype=torch.float32)
    ctr = torch.tensor(centers, dtype=torch.float32)[None, :]
    sig = torch.tensor(sigmas, dtype=torch.float32)[None, :]
    return (-0.5 * ((z_k[:, None] - ctr) / sig).square()).softmax(dim=1)


class TriBandBlock(nn.Module):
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
        # x_b: [B, 3, c, H, W]
        b, k, c, h, w = x_b.shape
        h_sp = self.conv_sp(x_b.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        h_sp = F.silu(self.bn_sp(h_sp)).reshape(b, k, c, h, w)
        h_ch = self.conv_ch(h_sp.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        out = x_b + self.bn_ch(h_ch).reshape(b, k, c, h, w)
        if self.use_band_mix:
            out = out + torch.einsum('ijc,bjchw->bichw', self.band_w.to(h_sp.dtype), h_sp)
        return F.silu(out)


class PriorOcc3BDecoder(nn.Module):
    """Unified single-stage E2E K=3 vertical-basis multi-scale 3D occupancy decoder.

    Returns delta logits [B, NZ * num_classes, Y, X] with exact 0.000 Step-0 init.
    """
    def __init__(self, base_dim=256, c=24, nz=16, num_classes=18,
                 z_range=(-1.0, 5.4), vert_w=64, use_band_mix=True,
                 use_vis_gate=True, use_sharp_skip=True, use_prior_anchor=True,
                 use_ground=False, detach_base=False,
                 centers=(0.0, 1.1, 2.8), sigmas=(0.35, 0.65, 1.10)):
        super().__init__()
        c_sem = (vert_w - 13) // 3
        if 13 + 3 * c_sem != vert_w:
            raise ValueError(f'vert_w={vert_w} must equal 13 + 3 * C_sem')
        self.c = c
        self.c_sem = c_sem
        self.nz = nz
        self.num_classes = num_classes
        self.use_vis_gate = use_vis_gate
        self.use_sharp_skip = use_sharp_skip
        self.use_prior_anchor = use_prior_anchor
        self.use_ground = use_ground
        self.detach_base = detach_base

        self.register_buffer(
            'phi', make_sharp_ground_phi(nz=nz, z_range=z_range, centers=centers, sigmas=sigmas),
            persistent=False)

        self.base_proj = nn.Conv2d(base_dim, c, 1, bias=False)
        self.stem_band = nn.Conv2d(7 + c_sem, c, 1, bias=False)
        if use_ground:
            self.stem_g = nn.Conv2d(2, c, 1, bias=False)
        self.band_emb = nn.Parameter(torch.zeros(1, 3, c, 1, 1))
        self.stem_bn = nn.BatchNorm2d(3 * c, momentum=0.05)

        self.enc1 = TriBandBlock(c, use_band_mix=use_band_mix)
        self.enc2 = TriBandBlock(c, use_band_mix=use_band_mix)
        self.enc3 = TriBandBlock(c, use_band_mix=use_band_mix)
        self.fuse = TriBandBlock(c, use_band_mix=use_band_mix)

        if use_vis_gate:
            self.vis_gate2 = nn.Conv2d(7, c, 1, bias=True)
            self.vis_gate1 = nn.Conv2d(7, c, 1, bias=True)
            nn.init.zeros_(self.vis_gate2.weight)
            nn.init.zeros_(self.vis_gate2.bias)
            nn.init.zeros_(self.vis_gate1.weight)
            nn.init.zeros_(self.vis_gate1.bias)

        if use_sharp_skip:
            self.sharp_skip = nn.Conv2d(c, c, 1, bias=False)

        self.out_conv = nn.Conv2d(3 * c, nz * num_classes, 1, bias=True)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        if use_prior_anchor:
            self.prior_gain = nn.Parameter(torch.zeros(c_sem))

    def _pool(self, x_b):
        b, k, c, h, w = x_b.shape
        return F.avg_pool2d(x_b.reshape(b * k, c, h, w), 2, ceil_mode=True).reshape(
            b, k, c, (h + 1) // 2, (w + 1) // 2)

    def _up(self, hi, hw):
        b, k, c, _, _ = hi.shape
        up = F.interpolate(hi.reshape(b * k, c, hi.shape[-2], hi.shape[-1]),
                           size=hw, mode='bilinear', align_corners=False)
        return up.reshape(b, k, c, hw[0], hw[1])

    def forward(self, vert64, base_bev, ground_pair=None, *, z_flip=False):
        b, _, ny, nx = vert64.shape
        out_dtype = base_bev.dtype
        c_sem = self.c_sem
        v_f = vert64.float()
        gv_list, sem_list, band_list = [], [], []
        for bi in range(3):
            sb = (2 - bi) if z_flip else bi
            gv = torch.cat((
                v_f[:, 0:4],
                v_f[:, 4 + sb:5 + sb],
                v_f[:, 7 + sb:8 + sb],
                v_f[:, 10 + sb:11 + sb],
            ), dim=1)  # [B, 7, Y, X]
            sem = v_f[:, 13 + c_sem * sb:13 + c_sem * (sb + 1)]  # [B, C_sem, Y, X]
            gv_list.append(gv)
            sem_list.append(sem)
            band_list.append(torch.cat((gv, sem), dim=1))

        base_in = base_bev.detach() if self.detach_base else base_bev
        w_dtype = self.stem_band.weight.dtype
        h_base = self.base_proj(base_in.to(w_dtype)).unsqueeze(1)  # [B, 1, c, Y, X]
        band_in = torch.stack(band_list, dim=1).reshape(b * 3, 7 + c_sem, ny, nx).to(w_dtype)
        h = h_base + self.stem_band(band_in).reshape(b, 3, self.c, ny, nx) + self.band_emb.to(w_dtype)
        if self.use_ground and ground_pair is not None:
            hg = self.stem_g(ground_pair.to(w_dtype))
            h = h.clone()
            h[:, 0] = h[:, 0] + hg

        x = F.silu(self.stem_bn(h.reshape(b, 3 * self.c, ny, nx))).reshape(b, 3, self.c, ny, nx)
        p1 = self.enc1(x)
        p2 = self.enc2(self._pool(p1))
        p3 = self.enc3(self._pool(p2))

        up2 = self._up(p3, p2.shape[-2:])
        if self.use_vis_gate:
            gv_1 = torch.stack(gv_list, dim=1).reshape(b * 3, 7, ny, nx)
            gv_2 = F.avg_pool2d(gv_1, 2, ceil_mode=True).to(self.vis_gate2.weight.dtype)
            g2 = torch.sigmoid(self.vis_gate2(gv_2)).reshape(b, 3, self.c, p2.shape[-2], p2.shape[-1])
            u2 = p2 + g2.to(p2.dtype) * up2
        else:
            u2 = p2 + up2

        up1 = self._up(u2, (ny, nx))
        if self.use_vis_gate:
            g1 = torch.sigmoid(self.vis_gate1(gv_1.to(self.vis_gate1.weight.dtype))).reshape(b, 3, self.c, ny, nx)
            u1 = p1 + g1.to(p1.dtype) * up1
        else:
            u1 = p1 + up1

        fused_b = self.fuse(u1)
        if self.use_sharp_skip:
            skip = self.sharp_skip(x.reshape(b * 3, self.c, ny, nx)).reshape(b, 3, self.c, ny, nx)
            fused_b = fused_b + skip
        fused = fused_b.reshape(b, 3 * self.c, ny, nx)
        delta = self.out_conv(fused)  # [B, NZ*num_classes, Y, X]

        if self.use_prior_anchor:
            phi = self.phi.flip(dims=(0,)) if z_flip else self.phi  # [NZ, 3]
            sem_3b = torch.log1p(torch.stack(sem_list, dim=1).clamp_min(0.) * 4.0)  # [B, 3, C_sem, Y, X]
            sem_z = torch.einsum('kb,mbcyx->mkcyx', phi, sem_3b)
            anchor = sem_z * self.prior_gain.float().view(1, 1, c_sem, 1, 1)
            d_view = delta.float().view(b, self.nz, self.num_classes, ny, nx)
            d_view[:, :, :c_sem] = d_view[:, :, :c_sem] + anchor
            delta = d_view.reshape(b, self.nz * self.num_classes, ny, nx)
        return delta.to(out_dtype)
