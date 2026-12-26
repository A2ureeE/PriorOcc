"""Inference-time, world-space free evidence from the current six RGB views."""
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl


@lru_cache(maxsize=4)
def _centers(device):
    # Match the float64, half-open cell coordinates of audit_history_cdf.
    # A float32 approximation of .4 can select a neighboring depth bin.
    xy = -40. + (np.arange(200) + .5) * .4
    z = -1. + (np.arange(16) + .5) * .4
    return torch.from_numpy(np.concatenate((xy, z))).to(device)


def _calibration(s2e, K, device):
    s2e, K = torch.as_tensor(s2e), torch.as_tensor(K)
    if s2e.shape != (6, 4, 4) or K.shape != (6, 3, 3):
        raise ValueError('Expected six camera extrinsics and resized intrinsics')
    if not s2e.is_cuda and not K.is_cuda:
        inv = np.linalg.inv(s2e.detach().numpy().astype(np.float64))
        matrix = np.concatenate([inv[:, :3].reshape(6, 12), K.detach().numpy().reshape(6, 9)], 1)
        return torch.from_numpy(matrix).to(device, non_blocking=True)
    # No host round trip for an already resident camera batch.
    inv, _ = torch.linalg.inv_ex(s2e.to(device=device, dtype=torch.float64))
    return torch.cat((inv[:, :3].reshape(6, 12), K.to(device=device, dtype=torch.float64).reshape(6, 9)), 1)


@triton.jit
def _dot(row, x, y, z):
    return tl.load(row) * x + tl.load(row + 1) * y + tl.load(row + 2) * z


@triton.jit
def _project(P, CDF, Peak, Frustum, Mat, Center, Output, BLOCK: tl.constexpr):
    # One thread per XYZ voxel. Only this block's active view is in registers.
    site = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Center + site // 3200)
    y = tl.load(Center + (site // 16) % 200)
    z = tl.load(Center + 200 + site % 16)
    total = tl.full((BLOCK,), 0., tl.float32)
    kept = tl.full((BLOCK,), 0., tl.float32)
    count = tl.full((BLOCK,), 0., tl.float32)
    for cam in tl.range(6, num_stages=1):
        mat = Mat + cam * 21
        sz = _dot(mat + 8, x, y, z) + tl.load(mat + 11)
        front = (sz >= 1.) & (sz < 45.)
        if tl.max(front.to(tl.int32), 0) != 0:
            sx = _dot(mat, x, y, z) + tl.load(mat + 3)
            sy = _dot(mat + 4, x, y, z) + tl.load(mat + 7)
            den = tl.where(front, _dot(mat + 18, sx, sy, sz), 1.)
            u = _dot(mat + 12, sx, sy, sz) / den + .5
            v = _dot(mat + 15, sx, sy, sz) / den + .5
            valid = front & (u >= 0.) & (u < 704.) & (v >= 0.) & (v < 256.)
            # Valid coordinates are nonnegative. Truncation implements floor.
            pixel = (v / 16.).to(tl.int32) * 44 + (u / 16.).to(tl.int32)
            d = ((sz - 1.) * 2.).to(tl.int32)
            ray = cam * 704 + pixel
            index = ray * 88 + d
            free = tl.load(CDF + index, valid, 0.)
            hit = tl.load(P + index, valid, 0.)
            peak = tl.load(Peak + ray, valid, -1)
            live = valid & ((hit > (1. / 88.)) | (d == peak))
            pt = Frustum + ((cam * 88 + d) * 704 + pixel) * 3
            px = tl.load(pt, live, 0.)
            py = tl.load(pt + 1, live, 0.)
            pz = tl.load(pt + 2, live, 0.)
            inside = (px >= -40.) & (px < 40.) & (py >= -40.) & (py < 40.) & (pz >= -1.) & (pz < 5.4)
            total += free
            kept += tl.where(live & inside, free, 0.)
            count += valid.to(tl.float32)
    denom = tl.maximum(count, 1.)
    tl.store(Output + 2 * site, total / denom)
    tl.store(Output + 2 * site + 1, kept / denom)


@torch.no_grad()
def visibility(dp, s2e, K, points):
    """Return [X,Y,Z,2] mean free and retained-bin free. No view gives (0,0).

    dp and points are the marginal and aligned frustum used for this lift.
    Project with the LiDAR-time calibration; no previous or future pose enters.
    Both channels use all in-view cameras in their denominator. A pruned bin
    or an out-of-grid central ray casts zero in the second channel only.
    """
    if (not dp.is_cuda or dp.shape != (6, 88, 16, 44) or points.device != dp.device
            or points.shape != (*dp.shape, 3) or points.dtype != torch.float32):
        raise ValueError('Expected CUDA depth [6,88,16,44] and its aligned FP32 XYZ frustum')
    with torch.cuda.device(dp.device):
        cal = _calibration(s2e, K, dp.device)
        p = dp.float().permute(0, 2, 3, 1).contiguous().view(-1, 88)
        free = (1. - p.cumsum(1)).clamp_(0., 1.)
        peak = p.argmax(1)
        out = torch.empty((200, 200, 16, 2), dtype=torch.float32, device=dp.device)
        # 640000 sites is an exact multiple of the block size.
        _project[(640000 // 128,)](p, free, peak, points.contiguous(), cal, _centers(dp.device),
                                    out, 128, num_warps=4, enable_fp_fusion=False)
        return out
