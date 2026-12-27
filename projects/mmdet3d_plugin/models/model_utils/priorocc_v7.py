"""PriorOcc-v7: Decoupled Geometry-Semantic Unified Joint-Energy Occupancy.

Strictly 2D-prior-upfront, end-to-end, single-pass, TWO unified modules (`<= 151k` params on
nuScenes — > 18k FEWER than `Real_Baseline_LSS 168,760`!):

  1. `JointEnergyLifterV7` + `lift_compact_v7` (2D -> 3D):
     - Unified `O(R*(D+C))` energy `E(d, c | ctx, q_2d)` on compact `64`-ch visual context `ctx`
       producing marginal depth `p(d)`, visual-only 2D anchor `s_vis(ctx)`, built-in trust
       `alpha_ray`, and live-nucleus conditional semantics `q(c|d)`.
     - Adds `vis_2d_ce_loss(s_vis_log, clean_seg_prob)` so `s_vis` stays sharp on pedestrians/cars
       even when `q_2d` is locally or globally poisoned at test time!
     - Fused 2-op GPU nucleus lift (`1 x index_add_` + `1 x scatter_reduce(amax)`) with REAL CDF
       ray-visibility (`v_free`, `v_occ`) and learnable continuous `K=4` vertical layers ->
       compact **`71`-ch** `[phys_k(20), gnd_m(17), elev_m(17), elev_p(17)]` (`2.2x` smaller than `156`-ch).

  2. `PriorOccV7DecoupledNet` (3D -> Occ, Single-Pass):
     - Shared single-pass visual-geo-vis FPN (`bev_vis` NEVER blindfolded!).
     - `1/2x` closed-form Bayesian consistency & temporal belief revision (`r_scene * r_loc` + `r_temp`).
     - Decoupled single primary decoder `P(occ) * P(c | occ)`:
         * Geometry branch predicts log odds of free space. The external semantic prior
           does not enter visual depth, live-bin selection, or the free-space posterior.
         * Semantic branch (`z_sem [B, X, Y, Z, 17]`, receives Bayesian-revised `sem_rev_51`).
       The occupied block is log-normalized before concatenation. Joint MAP can still
       choose free when occupied probability is spread over several semantic classes.
     - Both branches use complexity-gated high-res detail + train/eval-consistent sparse `O(K)` Taylor.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .priorocc_v6 import (
    JointEnergyLifter,
    LearnableVerticalBasis,
    _ResBlock2d,
    _balanced_bce,
    _polar_ray_coords,
    compute_ray_visibility,
    pillar_amax,
    ray_project_3d_to_2d_geo_corr_loss,
)


class JointEnergyLifterV7(JointEnergyLifter):
    """Unified `O(R*(D+C))` Joint Energy Lifter with direct visual-2D calibration helper."""

    visual_marginal = True

    def vis_2d_ce_loss(self, s_vis_log, clean_seg_prob, weight=0.25):
        """Soft cross-entropy supervising visual-only anchor `s_vis(ctx)` from clean 2D semantics."""
        qf = clean_seg_prob.float().clamp_min(0.0)
        q_mass = qf.sum(dim=1, keepdim=True)
        valid = (q_mass > 0.01).squeeze(1)
        if not bool(valid.any().item()):
            return s_vis_log.sum() * 0.0
        qn = (qf / q_mass.clamp_min(1e-6)).permute(0, 2, 3, 1)[valid]
        lp = F.log_softmax(s_vis_log.float().permute(0, 2, 3, 1)[valid], dim=-1)
        return float(weight) * (-(qn * lp).sum(dim=-1).mean())


class DensityRatioLifter(JointEnergyLifterV7):
    """Normalized low-rank p(depth|class) relative to the visual depth prior.

    Let R(d,k), A(k,c) be distributions over a latent component k. For
    each class normalize R(d,:) @ A(:,c) in expectation under p0(d).
    Thus J(d,c)=p0(d) R(d,:) @ B(:,c) has exactly the predicted class
    marginal, even when the learned depth likelihoods are very unequal.
    Only two low-rank factors are stored. No dense D x C tensor.
    """
    density_ratio = True
    locked = False

    def forward_marginal(self, base_depth_logits, ctx, q_2d=None):
        if q_2d is not None:
            raise ValueError('Only the image classifier supplies the semantic marginal')
        x = ctx.float()
        n, _, h, w = x.shape
        p0 = base_depth_logits.float().softmax(1)
        sv = self.s_vis(x)
        p = sv.float().softmax(1)
        r = self.u_head(x).float().view(n,self.rank,self.depth_channels,h,w)
        a = self.v_head(x).float().view(n,self.rank,self.sem_channels,h,w)
        # Positive floor bounds the inverse normalization even after softmax saturation.
        r = (self.scale_d.float()*r).softmax(1) * (1.-1e-4) + (1e-4/self.rank)
        a = (self.j_scale.float()*a).softmax(1)
        average = (r*p0[:,None]).sum(2)
        normalizer = (average[:,:,None]*a).sum(1)
        b = a * (p/normalizer)[:,None]
        # The control changes only the depth distribution used to lift.
        dp = p0 if self.locked else p0 * (r*b.sum(2)[:,:,None]).sum(1)
        left = r.permute(0,2,3,4,1).reshape(-1,self.rank)
        right = b.permute(0,3,4,1,2).reshape(-1,self.rank,self.sem_channels)
        return dp, sv, p0.new_zeros((n,1,h,w)), left, right

    def compute_live_joint_q(self, s_vis_log, q_2d, alpha, u_flat, v_flat,
                             cam_id, d_id, pix_id, hw_id, n_d, hw, use_prior=True):
        idx = (cam_id*n_d+d_id)*hw+hw_id
        value = torch.bmm(u_flat[idx,None,:],v_flat[pix_id]).squeeze(1)
        return value / value.sum(1,keepdim=True).clamp_min(1e-12)


def split_quantile(p, near_share, width, left, pixel):
    """Query conditional class distributions on a subset of depth intervals.

    A class sends near_share of its probability to the front of the depth
    CDF. Each bin takes its exact overlap with that prefix. Summing over the
    full ray recovers p. Clipping to the grid or pruning bins discards mass.
    """
    near = p * near_share
    far = p * (1. - near_share)
    cut = near.sum(1, keepdim=True)
    rest = far.sum(1, keepdim=True)
    pn = torch.where(cut > 0, near / cut.clamp_min(1e-30), p)
    pf = torch.where(rest > 0, far / rest.clamp_min(1e-30), p)
    f = ((cut.flatten().index_select(0, pixel) - left) / width.clamp_min(1e-12)).clamp(0., 1.)
    return torch.lerp(pf.index_select(0, pixel), pn.index_select(0, pixel), f[:, None])


class QuantileLifterV7(JointEnergyLifterV7):
    """Two ordered class pools, with the same parameters and visual depth as v7.

    The plan lives in the return value, never on the module. A subsequent
    history call cannot overwrite the current frame's training queries.
    """
    assignment = 'ordered'

    def forward_marginal(self, base_depth_logits, ctx, q_2d=None):
        dp, sv, alpha, _, v = super().forward_marginal(base_depth_logits, ctx, q_2d)
        if self.assignment == 'independent':
            return dp, sv, alpha, None, None
        left = dp.cumsum(1) - dp
        return dp, sv, alpha, (dp.flatten(), left.flatten()), v

    def compute_live_joint_q(self, s_vis_log, q_2d, alpha, u_flat, v_flat,
                             cam_id, d_id, pix_id, hw_id, n_d, hw, use_prior=True):
        p = s_vis_log.float().softmax(1)
        if use_prior and q_2d is not None:
            q = q_2d.float().clamp_min(0.)
            q = q / q.sum(1, keepdim=True).clamp_min(1e-6)
            p = torch.lerp(p, q, alpha * self.beta_p.sigmoid())
        p = p.permute(0, 2, 3, 1).reshape(-1, self.sem_channels)
        if self.assignment == 'independent':
            return p.index_select(0, pix_id)
        if self.assignment not in ('ordered', 'reverse') or self.rank != 2:
            raise ValueError('Expected rank two with ordered or reverse assignment')
        a = (self.j_scale * (v_flat[:, 0] - v_flat[:, 1])).sigmoid()
        if self.assignment == 'reverse':
            a = 1. - a
        idx = (cam_id * n_d + d_id) * hw + hw_id
        width, left = u_flat
        return split_quantile(p, a, width.index_select(0, idx), left.index_select(0, idx), pix_id)


def height_moments(low, high, denominator, independent):
    """Pooled class x linear-height moments and their matched rank-one control.

    Low and high are sums of live mass times q(c|d) times (1-z) and z.
    Replacing the two rows by the product of their marginals removes just
    this association. The support, total mass and height totals stay fixed.
    """
    low, high = low / denominator, high / denominator
    if independent:
        mass = low + high
        frac = high.sum(-1,keepdim=True) / mass.sum(-1,keepdim=True).clamp_min(1.e-12)
        low, high = mass*(1.-frac), mass*frac
    return low, high


def mapped_cityscapes(q):
    """Remove only legacy Cityscapes light/sign -> cone and train -> trailer mappings."""
    if q.ndim != 4 or q.size(1) != 17:
        raise ValueError('Expected [views,17,H,W] pseudo-label histograms')
    out = q.float().clamp_min(0.)
    out[:, 8:10] = 0.
    return out / out.sum(1, keepdim=True).clamp_min(1.e-8)


def prior_anchor(logits, external, *, learned=False):
    """Blend a segmentation histogram before the depth-dependent class update.

    The Bhattacharyya coefficient is at most one. Even a full-confidence
    external label cannot discard the visual distribution. Zero mass is an
    exact no-op. Legacy ID filtering is a property of the input source only.
    """
    if logits.shape != external.shape:
        raise ValueError('Prior and classifier logits must share camera order and resolution')
    q = (external if learned else external.detach()).float().clamp_min(0.)
    q = q / q.sum(1, keepdim=True).clamp_min(1.e-8)
    p = logits.float().softmax(1)
    root = q.clamp_min(1.e-12).sqrt() if learned else q.sqrt()
    agreement = (root * p.clamp_min(1.e-12).sqrt()).sum(1, keepdim=True).clamp_max(1.)
    # softmax(logits + shift) = (p + agreement*q) / (1 + agreement)
    shift = torch.log1p(agreement * q / p.clamp_min(1.e-12))
    return logits.float() + shift


def teacher_loss(logits, surface, png, mode):
    """Extra supervision on v9.0, never replacing its original surface CE.

    With correction, a visible cell supplies the support of a conditional
    softmax. Only a mixture of supported classes can receive a gradient.
    Missing teacher mass stays missing, including on partial overlap.
    The common denominator prevents rare accepted cells gaining extra weight.
    """
    if mode not in ('add', 'fill', 'correct'):
        raise ValueError('Unknown teacher policy')
    if logits.ndim != 4 or logits.shape != png.shape or logits.shape != surface.shape:
        raise ValueError('Expected aligned camera logits, surface labels and teacher')
    s = surface.detach() > 0
    q = png.detach().float().clamp_min(0)
    mass = q.sum(1, keepdim=True)
    valid = mass > .01
    q = q * valid / mass.clamp_min(1.e-8)
    if mode != 'add':
        empty = ~s.any(1, keepdim=True)
        keep = empty if mode == 'fill' else (empty | s)
        q = q * keep
        if mode == 'correct':
            logits = logits.float().masked_fill(~keep, -1.e9)
    return -(q * logits.float().log_softmax(1)).sum() / valid.sum().clamp_min(1)


def camera_target(surface, png, mode):
    """Training-only supervision for the shared encoder's camera maps.

    A visible projection takes precedence over an inconsistent pseudo label.
    On a mixed ray, redistribute the overlapping mass by geometric consensus.
    Unsupported rays can still learn from the complete image.
    """
    if mode == 'surface':
        return surface.detach()
    if png is None or surface.shape != png.shape:
        raise ValueError('Expected aligned surface and camera distributions')
    if mode == 'prior':
        return png.detach()
    if mode != 'repair':
        raise ValueError('Unknown semantic source')
    s, q = surface.detach().float(), png.detach().float()
    overlap = (s * q).clamp_min(0.).sqrt()
    # Retain every visible category, including those absent in Cityscapes.
    weight = s + overlap
    mass = weight.sum(1, keepdim=True)
    return torch.where(mass>0, weight / mass.clamp_min(1.e-8), q)


def layout_factors(probability, offsets, reverse=False):
    """Two extra factors for class-position / depth-gradient correspondence.

    Each pixel stores XY centres for 17 classes in feature-cell units. The
    depth term is a bounded central difference divided by local mass. The
    same two factors feed lift, joint support and the pair supervision.
    """
    n, d, h, w = probability.shape
    if offsets.shape != (n, h, w, 2, 17):
        raise ValueError('Expected class offsets in [views,H,W,2,17] order')
    p = probability.float()
    pad = F.pad(p, (1, 1, 1, 1), mode='replicate')
    def change(neg, pos):
        return 2. * (pos - neg) / (pos + neg + 2. * p).clamp_min(1.e-7)
    dx = change(pad[:, :, 1:-1, :-2], pad[:, :, 1:-1, 2:])
    dy = change(pad[:, :, :-2, 1:-1], pad[:, :, 2:, 1:-1])
    slopes = torch.stack((dx, dy), -1).reshape(-1, 2)
    centres = offsets.float().reshape(-1, 2, 17)
    return slopes, -centres if reverse else centres


def lift_compact_v7(pts_ego, depth_prob, ctx_feat, q_2d, vbasis, grid_config,
                    lifter_pack=None, use_prior=True, cap_p=None, tau=0.05, batch_size=1,
                    height_mode='layers', live_transform=None, landing=None, context_delta=None,
                    beam=None):
    """Fused 2-op GPU nucleus lift -> (B,C,NY,NX) visual and (B,71,NY,NX) compact.

    Views are flattened in scene-major order. Scene offsets apply to both
    sums and maxima before reduction, so coincident pillars cannot mix.

    `compact_71` packs `[phys_k(20), gnd_m(17), elev_m(17), elev_p(17)]` (`2.2x` smaller than `156`-ch).
    Uses strictly ONE `index_add_` (for all linear moments + context) and ONE `scatter_reduce(amax)`
    (for elevated peak semantics `elev_p`), plus NaN-safe `(var + 1e-6).sqrt()`.
    """
    n, d, h, w = depth_prob.shape
    if height_mode not in ('layers','paired','independent'):
        raise ValueError('Unknown height summary')
    if batch_size < 1 or n % batch_size:
        raise ValueError('Expected the same number of views in each scene')
    c_ctx = ctx_feat.shape[1]
    c_sem = 17
    x0, x1, dx = grid_config['x']
    y0, y1, dy = grid_config['y']
    z0, z1, _ = grid_config['z']
    nx, ny = round((x1 - x0) / dx), round((y1 - y0) / dy)
    n_bev = batch_size * ny * nx
    k_l = vbasis.k_layers
    dev = depth_prob.device
    thresh = (1.0 / d) if cap_p is None else float(cap_p)

    v_free_vol, v_occ_vol = compute_ray_visibility(depth_prob)

    with torch.no_grad():
        keep = depth_prob > thresh
        keep.scatter_(1, depth_prob.argmax(1, keepdim=True), True)
        live = keep.flatten().nonzero(as_tuple=False).squeeze(-1)
        pts_l = pts_ego.reshape(-1, 3).index_select(0, live)
        if landing is not None:
            pts_l = pts_l + landing(live)
        ix = ((pts_l[:, 0] - x0) / dx).floor().long()
        iy = ((pts_l[:, 1] - y0) / dy).floor().long()
        z = pts_l[:, 2]
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (z >= z0) & (z < z1)
        live = live[valid]
        ix, iy, z = ix[valid], iy[valid], z[valid]
        bev_idx = iy * nx + ix
        hw = h * w
        cam_id = torch.div(live, d * hw, rounding_mode='floor')
        if batch_size > 1:
            bev_idx = bev_idx + (cam_id // (n // batch_size)) * (ny * nx)
        rem = live - cam_id * (d * hw)
        d_id = torch.div(rem, hw, rounding_mode='floor')
        hw_id = rem - d_id * hw
        pix_id = cam_id * hw + hw_id

    if live.numel() == 0:
        z_ctx = ctx_feat.new_zeros((batch_size, c_ctx, ny, nx)) + depth_prob.sum() * 0.0
        z_cmp = ctx_feat.new_zeros((batch_size, k_l * 5 + 3 * c_sem, ny, nx))
        return z_ctx, z_cmp

    p_l = depth_prob.reshape(-1).index_select(0, live).float()
    vf_l = v_free_vol.reshape(-1).index_select(0, live).float()
    vo_l = v_occ_vol.reshape(-1).index_select(0, live).float()
    if lifter_pack is not None:
        s_vis_log, alpha, u_flat, v_flat, lifter = lifter_pack
        q_l = lifter.compute_live_joint_q(
            s_vis_log, q_2d, alpha, u_flat, v_flat,
            cam_id, d_id, pix_id, hw_id, d, hw, use_prior=use_prior,
        )
    elif use_prior and (q_2d is not None):
        q_l = q_2d.permute(0, 2, 3, 1).reshape(-1, c_sem).index_select(0, pix_id).float().clamp_min(0.0)
    else:
        q_l = torch.zeros((live.numel(), c_sem), device=dev, dtype=torch.float32)

    if beam is not None:
        if lifter_pack is None or landing is not None or context_delta is not None:
            raise ValueError('Use beam splitting only on original image rays with a class prior')
        bev_idx,src,fraction,q_l = beam(pts_ego,live,bev_idx,pix_id,grid_config,
                                       depth_prob,s_vis_log,q_l)
        p_l = p_l[src]*fraction
        vf_l,vo_l = vf_l[src]*fraction,vo_l[src]*fraction
        z,pix_id = z[src],pix_id[src]
    z_h = z.float()
    z_norm = ((z_h - z0) / max(z1 - z0, 1e-6)).clamp(0.0, 1.0)
    ctx_l = ctx_feat.permute(0, 2, 3, 1).reshape(-1, c_ctx).float().index_select(0, pix_id)
    if context_delta is not None:
        ctx_l = ctx_l + context_delta(live,pix_id)
    peak_q = q_l
    if live_transform is not None:
        if hasattr(live_transform, 'at_sites'):
            if beam is not None or landing is not None:
                raise ValueError('History projection requires original camera sites')
            changed = live_transform.at_sites(q_l, p_l, pix_id, n*hw, d_id,
                                              pts_ego.reshape(-1, 3).index_select(0, live))
        else:
            changed = live_transform(q_l, p_l, pix_id, n*hw, bev_idx, n_bev)
        # A diagnostic may hold either the pooled or peak channels fixed.
        q_l,peak_q = changed if isinstance(changed,tuple) else (changed,changed)
    basis_h = vbasis.assign_points(z_h)  # [S, K]
    wb = p_l[:, None] * basis_h
    w_gnd = wb[:, 0:1]
    w_elev = wb[:, 1:].sum(dim=1, keepdim=True)
    if height_mode!='layers':
        w_gnd = (p_l*(1.-z_norm))[:,None]
        w_elev = (p_l*z_norm)[:,None]

    # OP 1: Single fused index_add_ over [ctx(64), wb(K), wz(K), wz2(K), vf(K), vo(K), gnd_q(17), elev_q(17)]
    c_pack = c_ctx + 5 * k_l + 2 * c_sem
    pack_in = torch.cat((
        ctx_l * p_l[:, None],
        wb,
        wb * z_norm[:, None],
        wb * z_norm.square()[:, None],
        vf_l[:, None] * basis_h,
        vo_l[:, None] * basis_h,
        w_gnd * q_l,
        w_elev * q_l,
    ), dim=1)
    acc = torch.zeros((n_bev, c_pack), device=dev, dtype=torch.float32)
    acc.index_add_(0, bev_idx, pack_in)

    # OP 2: Single fused scatter_reduce(amax) for elevated peak semantics (17 ch only!)
    hc = p_l / (p_l + 0.02)
    b_elev = basis_h[:, 1:].amax(dim=1, keepdim=True)
    pk_vals = (hc[:, None] * b_elev) * peak_q
    elev_p = pillar_amax(bev_idx, pk_vals, n_bev)

    # Unpack moments (NaN-safe sqrt gradient on empty pillars)
    bev_c = acc[:, :c_ctx]
    o0 = c_ctx
    w_acc = acc[:, o0:o0 + k_l]; o0 += k_l
    wz_acc = acc[:, o0:o0 + k_l]; o0 += k_l
    wz2_acc = acc[:, o0:o0 + k_l]; o0 += k_l
    vf_acc = acc[:, o0:o0 + k_l]; o0 += k_l
    vo_acc = acc[:, o0:o0 + k_l]; o0 += k_l
    gnd_sum = acc[:, o0:o0 + c_sem]; o0 += c_sem
    elev_sum = acc[:, o0:o0 + c_sem]

    w_tot = w_acc.sum(dim=1, keepdim=True) + tau
    den = w_acc + tau
    mass_k = w_acc / w_tot
    conf_k = w_acc / den
    zm = wz_acc / den
    zs = conf_k * ((wz2_acc / den - zm.square()).clamp_min(0.0) + 1e-6).sqrt()
    vf_k = torch.log1p(vf_acc * 2.0)
    vo_k = torch.log1p(vo_acc * 2.0)
    phys_k = torch.stack((mass_k, zm, zs, vf_k, vo_k), dim=-1).view(n_bev, k_l * 5)

    if height_mode=='layers':
        gnd_m = gnd_sum / (w_acc[:, 0:1] + tau)
        elev_m = elev_sum / (w_acc[:, 1:].sum(dim=1, keepdim=True) + tau)
    else:
        gnd_m, elev_m = height_moments(gnd_sum,elev_sum,w_tot,height_mode=='independent')
    bev_vis = bev_c.view(batch_size, ny, nx, c_ctx).permute(0, 3, 1, 2)
    compact = torch.cat((phys_k, gnd_m, elev_m, elev_p), dim=1).view(batch_size, ny, nx, k_l * 5 + 3 * c_sem)
    return bev_vis, compact.permute(0, 3, 1, 2).contiguous()


class PriorOccV7DecoupledNet(nn.Module):
    """Single-Pass Geometry-Semantics Decoupled Unified Occupancy Network (`<= 97k` params!)."""

    def __init__(self, vis_dim=64, k_layers=4, c=32, out_c_geo=24, out_c_sem=40,
                 nz=16, num_classes=18, use_sem_prior=True, use_bayesian_rev=True,
                 use_hi_detail=True, use_sparse_taylor=True, active_thresh=0.01,
                 vbasis=None, z_range=(-1.0, 5.4), extra_sem_dim=0, factorized=True):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.k_layers = int(k_layers)
        self.c = int(c)
        self.out_c_geo = int(out_c_geo)
        self.out_c_sem = int(out_c_sem)
        self.nz = int(nz)
        self.num_classes = int(num_classes)
        self.c_sem = num_classes - 1  # 17
        self.factorized = factorized
        self.use_sem_prior = bool(use_sem_prior)
        self.use_bayesian_rev = bool(use_bayesian_rev)
        self.use_hi_detail = bool(use_hi_detail)
        self.use_sparse_taylor = bool(use_sparse_taylor)
        self.active_thresh = float(active_thresh)
        self.log17 = math.log(max(self.c_sem, 2))
        self.vbasis = vbasis if vbasis is not None else LearnableVerticalBasis(k_layers, nz, z_range)

        # Shared single-pass visual-geometric-visibility FPN (NEVER blindfolds bev_vis!)
        vg_in = vis_dim + k_layers * 5 + 3
        self.stem_vg = nn.Sequential(
            nn.Conv2d(vg_in, c, 1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU(),
        )
        self.b1 = _ResBlock2d(c)
        self.b2 = _ResBlock2d(c)
        self.b3 = _ResBlock2d(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)

        # 1/2x closed-form Bayesian consistency & temporal belief revision (4x cheaper than 1x!)
        if self.use_sem_prior:
            self.p_vg_head = nn.Conv2d(c, self.c_sem, 1)
            self.sem_embed = nn.Sequential(
                nn.Conv2d(3 * self.c_sem + int(extra_sem_dim), c, 1, bias=False),
                nn.BatchNorm2d(c, momentum=0.05),
            )
            if self.use_bayesian_rev:
                self.r_loc = nn.Conv2d(4, 1, 1)
                self.r_scene = nn.Linear(4, 1)
                self.r_temp = nn.Conv2d(4, 1, 1)
                nn.init.zeros_(self.r_loc.weight); nn.init.constant_(self.r_loc.bias, 2.0)
                nn.init.zeros_(self.r_scene.weight); nn.init.constant_(self.r_scene.bias, 2.0)
                nn.init.zeros_(self.r_temp.weight); nn.init.constant_(self.r_temp.bias, 0.5)

        # Shared complexity-gated high-res detail block with decoupled geo / sem gates
        if self.use_hi_detail:
            self.hi_dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
            self.hi_pw = nn.Conv2d(c, c, 1, bias=False)
            self.hi_bn = nn.BatchNorm2d(c, momentum=0.05)
            self.hi_gate_g = nn.Conv2d(1, 1, 1)  # pure k_geo -> ZERO semantic leakage!
            self.hi_gate_s = nn.Conv2d(2, 1, 1)  # [k_geo, k_sem_ex]
            nn.init.zeros_(self.hi_gate_g.weight); nn.init.constant_(self.hi_gate_g.bias, -1.0)
            nn.init.zeros_(self.hi_gate_s.weight); nn.init.constant_(self.hi_gate_s.bias, -1.0)

        # P(c) = (1 - P(free)) * P(c | occ) for occupied classes.
        self.fuse_geo = nn.Sequential(
            nn.Conv2d(c, out_c_geo, 3, padding=1, bias=False), nn.BatchNorm2d(out_c_geo, momentum=0.05), nn.SiLU(),
        )
        self.head_free = nn.Linear(out_c_geo, nz)
        self.k_proj_g = nn.Linear(out_c_geo, k_layers * 4)
        self.k_mlp_g = nn.Sequential(nn.Linear(4 + 5, 12), nn.SiLU(), nn.Linear(12, 2))
        nn.init.zeros_(self.k_mlp_g[-1].weight); nn.init.zeros_(self.k_mlp_g[-1].bias)

        self.fuse_sem = nn.Sequential(
            nn.Conv2d(c, out_c_sem, 3, padding=1, bias=False), nn.BatchNorm2d(out_c_sem, momentum=0.05), nn.SiLU(),
        )
        self.head_sem = nn.Linear(out_c_sem, nz * self.c_sem)
        self.k_proj_s = nn.Linear(out_c_sem, k_layers * 8)
        self.k_mlp_s = nn.Sequential(nn.Linear(8 + 5, 16), nn.SiLU(), nn.Linear(16, 2 * self.c_sem))
        nn.init.zeros_(self.k_mlp_s[-1].weight); nn.init.zeros_(self.k_mlp_s[-1].bias)

    def _safe_cos(self, a, b, dim=1):
        na = (a.square().sum(dim=dim, keepdim=True) + 1e-8).sqrt()
        nb = (b.square().sum(dim=dim, keepdim=True) + 1e-8).sqrt()
        return (a * b).sum(dim=dim, keepdim=True) / (na * nb)

    def _decode_branch(self, hb, pp, head_fn, k_proj, k_mlp, k_dim, c_out, basis):
        b, ny, nx, ch = hb.shape
        out = head_fn(hb).view(b, ny, nx, self.nz, c_out)
        if self.use_sparse_taylor:
            hb_f = hb.reshape(-1, ch)
            pp_f = pp.reshape(-1, self.k_layers, 5)
            out_f = out.reshape(-1, self.nz, c_out)
            act = ((pp_f[:, :, 0].sum(dim=1) > self.active_thresh)
                   | (pp_f[:, :, 2].sum(dim=1) > 0.05)).nonzero(as_tuple=False).squeeze(-1)
            if act.numel() > 0:
                kf = k_proj(hb_f.index_select(0, act)).view(-1, self.k_layers, k_dim)
                pp_a = pp_f.index_select(0, act)
                k0, k1 = k_mlp(torch.cat((kf, pp_a), dim=-1)).chunk(2, dim=-1)
                zm = pp_a[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
                z_res = torch.matmul(basis, torch.cat((k0 - zm * k1, k1), dim=1))
                if torch.is_grad_enabled():
                    out_f = out_f.index_add(0, act, z_res)
                else:
                    out_f.index_add_(0, act, z_res)
            return out_f.view(b, ny, nx, self.nz, c_out)
        kf = k_proj(hb).view(b, ny, nx, self.k_layers, k_dim)
        k0, k1 = k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
        zm = pp[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
        ab = torch.cat((k0 - zm * k1, k1), dim=3)
        z_res = torch.matmul(basis, ab.reshape(-1, 2 * self.k_layers, c_out)).view(b, ny, nx, self.nz, c_out)
        return out + z_res

    def _compute_agree_half(self, pv_h, sem_m_h, w_pil_h):
        sm_mass = sem_m_h.sum(dim=1, keepdim=True)
        qp = sem_m_h / sm_mass.clamp_min(1e-4)
        mr = (sm_mass / (w_pil_h + 0.05)).clamp(0.0, 2.0)
        ent = -(qp * qp.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / self.log17
        cos_vq = self._safe_cos(pv_h, qp, dim=1)
        l1_vq = (pv_h - qp).abs().sum(dim=1, keepdim=True)
        agree = torch.cat((mr, ent, cos_vq, l1_vq), dim=1)
        r_loc_l = self.r_loc(agree)
        ag_sc = (agree * w_pil_h).sum(dim=(2, 3)) / w_pil_h.sum(dim=(2, 3)).clamp_min(1e-4)
        r_sc_l = self.r_scene(ag_sc)
        return r_sc_l, r_loc_l, sm_mass

    # Only the RGB student is allowed to route semantics into geometry.
    early_semantics = False
    detach_early_input = False
    linear_height = False
    split_route = None

    def split_semantics(self, route):
        """Route pooled height evidence and local peaks using the same 1x1 weights."""
        if (route not in ('rows', 'peak', 'both') or not self.early_semantics
                or self.detach_early_input or self.use_bayesian_rev
                or self.sem_embed[0].in_channels != 3 * self.c_sem):
            raise ValueError('Expected rows, peak or both on a plain early student')
        self.split_route = route
        norm = self.sem_embed[1]
        self.peak_norm = nn.BatchNorm2d(norm.num_features, momentum=norm.momentum, affine=False)

    def _split_projection(self, evidence):
        # Hold both normalizers fixed across the three routing experiments.
        w = self.sem_embed[0].weight
        n = 2 * self.c_sem
        rows = self.sem_embed[1](F.conv2d(evidence[:, :n], w[:, :n]))
        peak = self.peak_norm(F.conv2d(evidence[:, n:], w[:, n:]))
        if self.split_route == 'rows':
            return rows, peak
        if self.split_route == 'peak':
            return peak, rows
        return rows + peak, None

    def _encode_bev(self, bev_vis, compact_71, hist_compact, extra_sem, return_aux):
        b, _, ny, nx = compact_71.shape
        d_phys = self.k_layers * 5
        phys = compact_71[:, :d_phys].float()
        sem_51 = compact_71[:, d_phys:d_phys + 3 * self.c_sem].float().clamp_min(0.0)
        phys_k = phys.view(b, self.k_layers, 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, bev_vis.device, dtype=torch.float32).expand(b, -1, -1, -1)

        # Single-pass shared visual-geometric-visibility FPN
        inputs = torch.cat((bev_vis.float(), phys, polar), dim=1)
        late = None
        if self.early_semantics:
            if not self.use_sem_prior or self.use_bayesian_rev or extra_sem is not None or hist_compact is not None:
                raise ValueError('Early semantic evidence requires a single-frame student')
            raw = self.stem_vg[1](self.stem_vg[0](inputs))
            # Cut only this feedback path in the control. The embedding
            # and all original supervision terms still receive gradients.
            evidence = sem_51.detach() if self.detach_early_input else sem_51
            if self.split_route is None:
                early = self.sem_embed(evidence)
            else:
                early, late = self._split_projection(evidence)
            s0 = self.stem_vg[2](raw + early)
        else:
            s0 = self.stem_vg(inputs)
        p1 = self.b1(s0)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True))
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True))
        vg2_m = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1_m = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2_m * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1_m * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)

        w_pil = phys_k[:, :, 0].sum(dim=1, keepdim=True)
        hi_feat = F.silu(self.hi_bn(self.hi_pw(self.hi_dw(s0)))) if self.use_hi_detail else None
        m_k = phys_k[:, :, 0].clamp(0.0, 1.0)
        k_geo = (phys_k[:, :, 2].sum(dim=1, keepdim=True) * 2.5
                 + (m_k * (1.0 - m_k)).sum(dim=1, keepdim=True) * 2.0).clamp(0.0, 1.0)

        # 1. No direct semantic input. Requires prior-independent BEV and moments upstream.
        u1_geo = u1 + (torch.sigmoid(self.hi_gate_g(k_geo)) * hi_feat if self.use_hi_detail else 0.0)
        hb_geo = self.fuse_geo(u1_geo).permute(0, 2, 3, 1)

        # 2. 1/2x Bayesian consistency & temporal belief revision for Semantic branch
        p_vg_log = None
        r_scene_l = None
        r_loc_l = None
        pv_h = None
        w_pil_h = None
        u1_sem = u1
        k_sem_ex = torch.zeros_like(w_pil)

        if self.use_sem_prior:
            if return_aux or self.use_bayesian_rev:
                p_vg_log = self.p_vg_head(u2)
                pv_h = F.softmax(p_vg_log.detach(), dim=1)
                w_pil_h = F.avg_pool2d(w_pil, 2, ceil_mode=True)
            if self.use_bayesian_rev or extra_sem is not None:
                sem_m_pil = 0.5 * (sem_51[:, :self.c_sem] + sem_51[:, self.c_sem:2 * self.c_sem])
                has_sem = (sem_m_pil.sum(dim=1, keepdim=True) > 1e-4).float()

            if self.use_bayesian_rev:
                sem_m_h = F.avg_pool2d(sem_m_pil, 2, ceil_mode=True)
                r_scene_l, r_loc_l, _ = self._compute_agree_half(pv_h, sem_m_h, w_pil_h)
                r_sc = torch.sigmoid(2.5 * r_scene_l).view(b, 1, 1, 1)
                r_lc = F.interpolate(torch.sigmoid(2.0 * r_loc_l), size=(ny, nx), mode='bilinear', align_corners=False)
                r_eff = r_sc * r_lc * has_sem
                if hist_compact is not None:
                    h_51 = hist_compact[:, d_phys:d_phys + 3 * self.c_sem].float().clamp_min(0.0)
                    hm_pil = 0.5 * (h_51[:, :self.c_sem] + h_51[:, self.c_sem:2 * self.c_sem])
                    hm_h = F.avg_pool2d(hm_pil, 2, ceil_mode=True)
                    h_mass_h = hm_h.sum(dim=1, keepdim=True)
                    hp_h = hm_h / h_mass_h.clamp_min(1e-4)
                    cos_vh = self._safe_cos(pv_h, hp_h, dim=1)
                    l1_vh = (pv_h - hp_h).abs().sum(dim=1, keepdim=True)
                    ent_h = -(hp_h * hp_h.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / self.log17
                    mr_h = (h_mass_h / (w_pil_h + 0.05)).clamp(0.0, 2.0)
                    rt_h = torch.sigmoid(self.r_temp(torch.cat((cos_vh, l1_vh, ent_h, mr_h), dim=1)))
                    r_t = F.interpolate(rt_h, size=(ny, nx), mode='bilinear', align_corners=False)
                    r_t = r_t * (hm_pil.sum(dim=1, keepdim=True) > 1e-4).float()
                    sem_rev = r_eff * sem_51 + (1.0 - r_eff) * r_t * h_51
                else:
                    sem_rev = r_eff * sem_51
            else:
                sem_rev = sem_51
                if extra_sem is not None:
                    r_eff = has_sem

            if extra_sem is not None:
                sem_in = torch.cat((sem_rev, r_eff * extra_sem.float()), dim=1)
            else:
                sem_in = sem_rev
            if not self.early_semantics:
                late = self.sem_embed(sem_in)
            u1_sem = F.silu(u1 if late is None else u1 + late)
            mean = sem_rev[:, self.c_sem:2 * self.c_sem]
            if self.linear_height:
                mean = mean + sem_rev[:,:self.c_sem]
            k_sem_ex = (sem_rev[:, 2 * self.c_sem:] - mean).clamp_min(0.0).amax(
                dim=1, keepdim=True).clamp(0.0, 1.0)

        if self.use_hi_detail:
            u1_sem = u1_sem + torch.sigmoid(self.hi_gate_s(torch.cat((k_geo, k_sem_ex), dim=1))) * hi_feat
        hb_sem = self.fuse_sem(u1_sem).permute(0, 2, 3, 1)

        pp = phys_k.permute(0, 3, 4, 1, 2)  # [B, Y, X, K, 5]
        aux = None
        if return_aux:
            aux = dict(p_vg_log=p_vg_log, r_scene_logit=r_scene_l, r_loc_logit=r_loc_l,
                       pv_h=pv_h, w_pil_h=w_pil_h)
        return hb_geo, hb_sem, pp, aux

    @torch.no_grad()
    def predict_labels(self, bev_vis, compact_71, *, hist_compact=None, extra_sem=None):
        """Exact joint MAP for inference, omitting the class head on provably free columns.

        Since every normalized log class probability is <= 0, a positive
        free logit wins regardless of the semantic distribution. Zero is a
        possible tie and the occupied class comes first in joint argmax.
        """
        if self.training or not self.factorized or self.c_sem > 255:
            raise ValueError('Label-only decoding requires eval mode and factorized byte labels')
        hg, hs, pp, _ = self._encode_bev(bev_vis, compact_71, hist_compact, extra_sem, False)
        b, ny, nx, ch = hs.shape
        _, basis = self.vbasis.phi_and_taylor_basis()
        free = self._decode_branch(hg, pp, self.head_free, self.k_proj_g, self.k_mlp_g,
                                   4, 1, basis).reshape(-1, self.nz)
        ids = (free.amin(1) <= 0.).nonzero(as_tuple=True)[0]
        labels = torch.full(free.shape, self.c_sem, device=free.device, dtype=torch.uint8)
        if ids.numel():
            feats = hs.reshape(-1, ch).index_select(0, ids)[None, None]
            phys = pp.reshape(-1, self.k_layers, 5).index_select(0, ids)[None, None]
            sem = self._decode_branch(feats, phys, self.head_sem, self.k_proj_s, self.k_mlp_s,
                                      8, self.c_sem, basis)[0, 0]
            if hasattr(self,'column'):
                sem = self.column(sem,compact_71,ids)
            score, cls = F.log_softmax(sem, -1).max(-1)
            pred = cls.masked_fill(free.index_select(0, ids) > score, self.c_sem)
            labels.index_copy_(0, ids, pred.byte())
        return labels.view(b, ny, nx, self.nz).transpose(1, 2)

    def forward(self, bev_vis, compact_71, *, hist_compact=None, extra_sem=None, return_aux=False):
        # Release transient BEV features before decoding the 18-class volume.
        hb_geo, hb_sem, pp, aux = self._encode_bev(
            bev_vis, compact_71, hist_compact, extra_sem, return_aux)
        phi, basis = self.vbasis.phi_and_taylor_basis()
        z_free = self._decode_branch(hb_geo, pp, self.head_free, self.k_proj_g, self.k_mlp_g, 4, 1, basis)
        z_sem = self._decode_branch(hb_sem, pp, self.head_sem, self.k_proj_s, self.k_mlp_s, 8, self.c_sem, basis)
        if hasattr(self,'column'):
            z_sem = self.column(z_sem,compact_71)
        if self.factorized:
            # sum_c exp(z_sem[c]) = 1, hence P(free) = sigmoid(z_free).
            z_sem = F.log_softmax(z_sem, dim=-1)
        logits = torch.cat((z_sem, z_free), dim=-1).permute(0, 2, 1, 3, 4)  # [B, X, Y, Z, 18]

        if not return_aux:
            return logits
        aux['phi'] = phi
        return logits, aux

    def compute_pvg_loss(self, p_vg_log, labels, mask, weight=0.25):
        """Supervise 1/2x visual-geometric 3D pillar distribution directly from Occ3D GT (zero extra labels)."""
        if p_vg_log is None:
            return labels.float().sum() * 0.0
        # Aggregate per-pillar majority/occupied class over Z and downsample to 1/2x
        b, x, y, z = labels.shape
        valid = mask.bool() & (labels < self.c_sem)
        if not bool(valid.any().item()):
            return p_vg_log.sum() * 0.0
        # Sample valid voxels directly onto nearest 1/2x cell
        idx = valid.nonzero(as_tuple=False)  # [M, 4]: (b, x, y, z)
        hy, hx = p_vg_log.shape[-2:]
        iy_h = (idx[:, 2] // 2).clamp(0, hy - 1)
        ix_h = (idx[:, 1] // 2).clamp(0, hx - 1)
        pred_v = p_vg_log.permute(0, 2, 3, 1)[idx[:, 0], iy_h, ix_h]  # [M, 17]
        return float(weight) * F.cross_entropy(pred_v.float(), labels[valid].long())
