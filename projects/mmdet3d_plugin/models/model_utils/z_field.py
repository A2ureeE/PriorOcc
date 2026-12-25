"""Decoupled 3D sparse ray-visibility and height-semantic decoding (Z-Field).

Eliminates 2D-trunk hijacking caused by cramming vertical evidence into a flat
BEV CNN. Instead, projects ONLY sparse excess-nucleus rays into 3D voxel
coordinates (x, y, z) in O(M) via index_add_ (zero dense [D, C] volumes, zero
3D spatial convolutions) to accumulate:
  - v_hit:    per-voxel surface hit mass
  - v_front:  per-voxel front-of-surface ray passage (free-space proof)
  - v_shadow: per-voxel behind-surface ray mass (occlusion shadow proof)
  - v_sem:    per-voxel normalized 17-class semantic hit posterior

A zero-initialized ZFieldResidualHead applies a 1D depthwise vertical
convolution (along Z only, kernel_size=3) and pointwise MLP directly on top
of the frozen 2D BEV logits at every (x, y, z), cleanly resolving free vs
occupied and ground/car/truck/wall/VRU without modifying the 2D base trunk.
"""
import torch
from torch import nn
import torch.nn.functional as F


def sparse_voxel_visibility(points, depth, semantic, assignment, grid, nz, *,
                            eps=0.10, max_bins=None, side_weights=None):
    """Accumulate sparse 3D visibility & semantic hit fields in [B, X, Y, Z, *].

    Args:
        points:     [B, N, D, H, W, 3] ego-frame ray points (already subcell-placed)
        depth:      [B, N, D, H, W] depth posterior probabilities
        semantic:   [B*N, C, H, W] 2D semantic probabilities (C=17)
        assignment: optional Assignment(rank, tilt) from ray_coupling
        grid:       dict with keys 'x', 'y', 'z' -> [min, max, step]
        nz:         number of vertical voxel bins along Z
    Returns:
        v_geo: [B, X, Y, Z, 3] = (v_hit, v_front, v_shadow)
        v_sem: [B, X, Y, Z, C] = normalized sparse per-voxel semantic hits
    """
    b, n, d, h, w = depth.shape
    c = semantic.size(1)
    nx, ny = (round((grid[k][1] - grid[k][0]) / grid[k][2]) for k in 'xy')
    x0, _, dx = grid['x']
    y0, _, dy = grid['y']
    z0, z1, _ = grid['z']
    dz = (z1 - z0) / float(nz)
    n_vox = nx * ny * nz
    cap = max(1, d // 3) if max_bins is None else max_bins
    hw = h * w

    p = depth.flatten(0, 1).float()
    if side_weights is None:
        from .ray_coupling import surface_sides
        sides = surface_sides(p)
    else:
        sides = side_weights.flatten(0, 1).float()
    pts_flat = points.flatten(0, 1).float().reshape(-1, 3)

    # 1. Hit-Nucleus (~5.5% of bins): accumulates v_hit and v_sem
    with torch.no_grad():
        if assignment is not None:
            r, t = assignment
            peak = torch.maximum(r * t.amax(1, True), r * t.amin(1, True))
            scores = p * (1. + peak)
        else:
            scores = p
        keep_hit = p > (1. / d)
        keep_hit.scatter_(1, scores.argmax(1, keepdim=True), True)
        if cap < d and (keep_hit.sum(1).max().item() > cap):
            k_sel = scores.topk(cap, dim=1, sorted=False).indices
            keep_hit = keep_hit & torch.zeros_like(keep_hit).scatter_(1, k_sel, True)
        live_h = torch.where(keep_hit.flatten())[0]
        if live_h.numel() > 0:
            xyz_h = pts_flat.index_select(0, live_h)
            xi = ((xyz_h[:, 0] - x0) / dx).floor().long()
            yi = ((xyz_h[:, 1] - y0) / dy).floor().long()
            zi = ((xyz_h[:, 2] - z0) / dz).floor().long()
            in_h = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny) & (zi >= 0) & (zi < nz)
            live_h = live_h[in_h]
            bi_h = live_h // (n * d * hw)
            vox_h = (((bi_h * nx + xi[in_h]) * ny + yi[in_h]) * nz + zi[in_h])
            pix_h = (live_h // (d * hw)) * hw + (live_h % hw)

    v_hit_f = depth.new_zeros((b * n_vox,), dtype=torch.float32)
    v_sem_f = depth.new_zeros((b * n_vox, c), dtype=torch.float32)
    if live_h.numel() > 0:
        w_h = p.flatten().index_select(0, live_h)
        q_flat = semantic.float().permute(0, 2, 3, 1).reshape(-1, c)
        q_h = q_flat.index_select(0, pix_h)
        if assignment is not None:
            rk_h = assignment.rank.flatten().index_select(0, live_h)
            tl_flat = assignment.tilt.float().permute(0, 2, 3, 1).reshape(-1, c)
            tl_h = tl_flat.index_select(0, pix_h)
            q_h = (q_h * (1. + rk_h[:, None] * tl_h)).clamp_min(0.)
        v_hit_f = v_hit_f.index_add(0, vox_h, w_h)
        v_sem_f = v_sem_f.index_add(0, vox_h, w_h[:, None] * q_h)

    # 2. Side-Support: symmetric budget for front-of-surface (free) vs shadow
    with torch.no_grad():
        thresh_s = 4. * eps / d
        pos_mask = sides > thresh_s
        neg_mask = sides < -thresh_s
        cap_half = max(1, cap // 2)
        if cap_half < d:
            if pos_mask.any() and (pos_mask.sum(1).max().item() > cap_half):
                kp = sides.topk(cap_half, dim=1, sorted=False).indices
                pos_mask = pos_mask & torch.zeros_like(pos_mask).scatter_(1, kp, True)
            if neg_mask.any() and (neg_mask.sum(1).max().item() > cap_half):
                kn = (-sides).topk(cap_half, dim=1, sorted=False).indices
                neg_mask = neg_mask & torch.zeros_like(neg_mask).scatter_(1, kn, True)
        keep_s = pos_mask | neg_mask
        live_s = torch.where(keep_s.flatten())[0]
        if live_s.numel() > 0:
            xyz_s = pts_flat.index_select(0, live_s)
            xi = ((xyz_s[:, 0] - x0) / dx).floor().long()
            yi = ((xyz_s[:, 1] - y0) / dy).floor().long()
            zi = ((xyz_s[:, 2] - z0) / dz).floor().long()
            in_s = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny) & (zi >= 0) & (zi < nz)
            live_s = live_s[in_s]
            bi_s = live_s // (n * d * hw)
            vox_s = (((bi_s * nx + xi[in_s]) * ny + yi[in_s]) * nz + zi[in_s])

    v_front_f = depth.new_zeros((b * n_vox,), dtype=torch.float32)
    v_shadow_f = depth.new_zeros((b * n_vox,), dtype=torch.float32)
    if live_s.numel() > 0:
        sw = sides.flatten().index_select(0, live_s)
        v_front_f = v_front_f.index_add(0, vox_s, sw.clamp_min(0.))
        v_shadow_f = v_shadow_f.index_add(0, vox_s, (-sw).clamp_min(0.))

    # Normalize softly so sparse boundaries stay bounded and well-conditioned.
    v_sem_norm = v_sem_f / (v_hit_f[:, None] + 0.05)
    v_hit_n = torch.log1p(v_hit_f * 4.0)
    v_front_n = torch.log1p(v_front_f * 0.5)
    v_shadow_n = torch.log1p(v_shadow_f * 0.5)
    v_geo = torch.stack((v_hit_n, v_front_n, v_shadow_n), dim=-1).view(b, nx, ny, nz, 3)
    v_sem = v_sem_norm.view(b, nx, ny, nz, c)
    return v_geo, v_sem


class ZFieldResidualHead(nn.Module):
    """Zero-initialized decoupled 1D-vertical (Z-only) residual occupancy head.

    Refines frozen 2D-BEV logits [N_vox, 18] given per-voxel 3D visibility
    [v_hit, v_front, v_shadow], sparse semantic hits v_sem [17], and normalized
    height z_norm [1]. Uses ONLY a depthwise 1D convolution along Z (no 3D
    spatial convs, zero 2D trunk hijacking).
    """

    def __init__(self, num_classes=18, sem_classes=17, hidden=32, use_sem=True):
        super().__init__()
        self.num_classes = num_classes
        self.sem_classes = sem_classes
        self.use_sem = use_sem
        in_dim = num_classes + 3 + sem_classes + 1
        self.in_proj = nn.Linear(in_dim, hidden)
        self.z_conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.mid_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, num_classes)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, base_logits, v_geo, v_sem, nz):
        """Refine logits per pillar column.

        Args:
            base_logits: [M, nz, 18] (M = number of XY pillars)
            v_geo:       [M, nz, 3]  = (v_hit, v_front, v_shadow)
            v_sem:       [M, nz, 17] = sparse semantic hits (zeroed if not use_sem)
            nz:          vertical bin count
        Returns:
            refined:     [M, nz, 18]
        """
        m = base_logits.size(0)
        z_norm = torch.linspace(0., 1., nz, device=base_logits.device,
                                dtype=base_logits.dtype).view(1, nz, 1).expand(m, nz, 1)
        sem_in = v_sem if self.use_sem else torch.zeros_like(v_sem)
        x = torch.cat((base_logits, v_geo, sem_in, z_norm), dim=-1)
        h = F.silu(self.in_proj(x))
        # Depthwise 1D vertical conv along Z only: [M, H, Z] -> [M, Z, H]
        hz = self.z_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + F.silu(self.mid_proj(F.silu(hz)))
        return base_logits + self.out_proj(h)

    def forward_volume(self, logits_vol, v_geo_vol, v_sem_vol):
        """Volume convenience wrapper for [B, X, Y, Z, C] tensors."""
        b, nx, ny, nz, _ = logits_vol.shape
        out = self.forward(
            logits_vol.reshape(b * nx * ny, nz, self.num_classes),
            v_geo_vol.reshape(b * nx * ny, nz, 3),
            v_sem_vol.reshape(b * nx * ny, nz, self.sem_classes),
            nz,
        )
        return out.view(b, nx, ny, nz, self.num_classes)
