"""Frozen-feature nuScenes mini comparison. Parameter counts differ across architectures.

Compares 4 models across 2 seeds (0, 1), 6 epochs, identical `323 train / 81 val` keyframes
(`scene-0103, scene-0916`), real Occ3D `200x200x16` GT, RTX 5060:
  1. `Real_Baseline_LSS`       (168,760 params): FlashOcc LSS baseline
  2. `Real_PriorOcc_v33`       (150,129 params): previous v3.3
  3. `Real_PriorOcc_v6_C`      (159,234 params): v6 unified single-pass
  4. `Real_PriorOcc_v7_Unified`(<= 165,000 params): v7 Decoupled Geo-Sem + fused 71-ch lift
     + direct visual CE and a visible-VRU proxy for local corruption.
  5. Real_v7_coupled: previous v7 equations on the same corrected evaluation protocol.
  6. Real_PriorOcc_v61: v6 with full K4 fused lift and v7 supervision.
  7. Real_v7_weighted and Real_v7_joint: training-only controls for ray attribution.
  8. Real_v72_quantile: J training with a two-pool quantile transport plan.
  9. Real_v73_conditional: same inference as v7.2, add log IoU conditioned on occupancy.
"""
import argparse
from functools import partial
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import types
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import priorocc_surface_pairs as surface
from tools.eval import first_surface_joint
from tools.eval import city_supervision
from tools.eval import foreground_transfer
from tools.eval import foreground_order
from tools.eval import edge_transport
from tools.eval import physical_surface
from tools.eval import teacher_response
from tools.eval import teacher_members
from tools.eval import bev_orientation
from tools.eval import temporal_credit

_pkg = types.ModuleType('_v7_real')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_v7_real.priorocc_v4')
pv6 = importlib.import_module('_v7_real.priorocc_v6')
pv7 = importlib.import_module('_v7_real.priorocc_v7')
subcell = importlib.import_module('_v7_real.priorocc_subcell')
calibrated = importlib.import_module('_v7_real.priorocc_calibrated')
ground_ray = importlib.import_module('_v7_real.priorocc_ground_ray')
column_semantics = importlib.import_module('_v7_real.priorocc_column_semantics')
visual_transport = importlib.import_module('_v7_real.priorocc_visual_transport')
beam_transport = importlib.import_module('_v7_real.priorocc_beam')

CACHE_FILE = Path('/mnt/c/Users/A2ure1/.gemini/antigravity/brain/80098c9c-f1d5-4c56-b5d2-5cf46c240d80/scratch/nusc_mini_cache/index_v1.pt')

IMG_H, IMG_W = 256, 704
FH, FW = 16, 44
DOWNSAMPLE = 16
D_MIN, D_MAX, D_STEP = 1.0, 45.0, 0.5
D_BINS = 88
GRID_CFG = dict(x=(-40.0, 40.0, 0.4), y=(-40.0, 40.0, 0.4), z=(-1.0, 5.4, 0.4))
NX, NY, NZ = 200, 200, 16
C_SEM, C_OCC = 17, 18
DENSITY_STUDENTS = ('Real_v87_density', 'Real_v87_locked')
GEOMETRY_STUDENTS = ('Real_v95_binary','Real_v95_credit')
EARLY_STUDENTS = ('Real_v90_early', 'Real_v90_height', 'Real_v90_independent', 'Real_v93_detach') + GEOMETRY_STUDENTS
SPLIT_STUDENTS = ('Real_v96_rows', 'Real_v96_peak', 'Real_v96_both')
CAMERA_STUDENTS = ('Real_v100_surface','Real_v100_prior','Real_v100_repair')
SCALE_STUDENTS = ('Real_v101_surface','Real_v101_pooled','Real_v101_assign')
SCALE_TEACHER = SCALE_STUDENTS[1:]
V9_TEACHER = ('Real_v103_add', 'Real_v103_fill', 'Real_v103_correct')
FIRST_STUDENTS = tuple('Real_v105_' + tag for tag in first_surface_joint.MODES)
CITY_STUDENTS = tuple('Real_v106_' + tag for tag in city_supervision.MODES)
TRANSFER_STUDENTS = tuple('Real_v109_' + tag for tag in foreground_transfer.MODES)
EDGE_STUDENTS = tuple('Real_v110_' + tag for tag in edge_transport.MODES)
HEIGHT_STUDENTS = tuple('Real_v111_' + tag for tag in calibrated.MODES)
PROXY_STUDENTS = tuple('Real_v112_' + tag for tag in physical_surface.MODES)
ORDER_STUDENTS = tuple('Real_v113_' + tag for tag in foreground_order.MODES)
GROUND_STUDENTS = tuple('Real_v115_' + tag for tag in ground_ray.MODES)
RESPONSE_STUDENTS = tuple('Real_v117_' + tag for tag in teacher_response.MODES)
COLUMN_STUDENTS = tuple('Real_v125_' + tag for tag in column_semantics.MODES)
MEMBER_STUDENTS = tuple('Real_v127_' + tag for tag in teacher_members.MODES)
MEMBER_STUDENTS += tuple('Real_v138_' + tag for tag in teacher_members.GROUPED)
VISUAL_STUDENTS = tuple('Real_v128_' + tag for tag in visual_transport.MODES)
BEAM_STUDENTS = tuple('Real_v135_' + tag for tag in beam_transport.MODES)
FOREGROUND_STUDENTS = TRANSFER_STUDENTS + COLUMN_STUDENTS
CITY_TRAIN = CITY_STUDENTS[1:] + FOREGROUND_STUDENTS + EDGE_STUDENTS[1:] + RESPONSE_STUDENTS + MEMBER_STUDENTS
TRAIN_AUX = CITY_TRAIN + EDGE_STUDENTS[:1] + ORDER_STUDENTS
NORMALIZED_STUDENTS = (FIRST_STUDENTS + CITY_STUDENTS[:1] + TRAIN_AUX + HEIGHT_STUDENTS + VISUAL_STUDENTS
                       + PROXY_STUDENTS + GROUND_STUDENTS + BEAM_STUDENTS)
SURFACE_STUDENTS = (('Real_v86_surface',) + DENSITY_STUDENTS + EARLY_STUDENTS + SPLIT_STUDENTS
                    + CAMERA_STUDENTS[:1] + NORMALIZED_STUDENTS)
LAYOUT_STUDENTS = ('Real_v98_layout', 'Real_v98_combined')
NORMALIZED_PRIORS = ('Real_v98_norm', 'Real_v98_combined')
PNG_STUDENTS = ('Real_v97_supervise', 'Real_v97_prior', 'Real_v97_both', 'Real_v98_norm') + LAYOUT_STUDENTS + CAMERA_STUDENTS[1:]
PRIOR_INPUTS = ('Real_v97_prior', 'Real_v97_both', 'Real_v98_norm') + LAYOUT_STUDENTS
PNG_TARGETS = ('Real_v97_supervise', 'Real_v97_both')
STUDENT_VARIANTS = ('Real_v8_student', 'Real_v8_pair') + SURFACE_STUDENTS + PNG_STUDENTS + SCALE_STUDENTS + V9_TEACHER
PAIR_VARIANTS = ('Real_v8_pair', 'Real_v82_order') + SURFACE_STUDENTS + PNG_STUDENTS + SCALE_STUDENTS + V9_TEACHER
CONDITIONAL_VARIANTS = ('Real_v73_conditional', 'Real_v74_independent', 'Real_v74_loss_only', 'Real_v82_order') + STUDENT_VARIANTS
QUANTILE_VARIANTS = ('Real_v72_quantile', 'Real_v73_conditional', 'Real_v74_independent', 'Real_v82_order')
JOINT_VARIANTS = ('Real_v7_joint',) + QUANTILE_VARIANTS + STUDENT_VARIANTS
WEIGHTED_VARIANTS = JOINT_VARIANTS + ('Real_v7_weighted',)


def make_frustum_ego(s2e, K, device):
    d_vals = (torch.arange(D_BINS, device=device, dtype=torch.float32) + 0.5) * D_STEP + D_MIN
    us = (torch.arange(FW, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    vs = (torch.arange(FH, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    dd, vv, uu = torch.meshgrid(d_vals, vs, us, indexing='ij')
    pts_pix = torch.stack((uu * dd, vv * dd, dd), dim=-1).view(1, -1, 3)
    comb = torch.matmul(s2e[:, :3, :3].float().to(device), torch.linalg.inv(K.float().to(device)))
    t = s2e[:, :3, 3].float().to(device)
    return (torch.matmul(pts_pix, comb.transpose(1, 2)) + t[:, None, :]).view(len(s2e), D_BINS, FH, FW, 3)


def warp_bev_se3(bev, prev2cur):
    x0, x1, dx = GRID_CFG['x']; y0, y1, dy = GRID_CFG['y']
    ys = torch.arange(NY, device=bev.device, dtype=torch.float32) * dy + y0 + 0.5 * dy
    xs = torch.arange(NX, device=bev.device, dtype=torch.float32) * dx + x0 + 0.5 * dx
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    c2p = torch.linalg.inv(prev2cur.float().to(bev.device))
    xp = c2p[0, 0] * xx + c2p[0, 1] * yy + c2p[0, 3]
    yp = c2p[1, 0] * xx + c2p[1, 1] * yy + c2p[1, 3]
    grid = torch.stack((2.0 * (xp - x0) / (x1 - x0) - 1.0, 2.0 * (yp - y0) / (y1 - y0) - 1.0), dim=-1).unsqueeze(0)
    return F.grid_sample(bev.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def pack_prior(q, layout):
    """Store probability and first moments so label merging also merges positions."""
    n,c,h,w = q.shape
    if c != 17 or layout.shape != (n,h,w,2,17):
        raise ValueError('Expected matched histograms and class centres')
    first = layout.permute(0,3,4,1,2).float() * q[:,None]
    return torch.cat((q,first.flatten(1,2)),1)


def unpack_prior(x):
    if x.ndim != 4 or x.size(1) != 51:
        raise ValueError('Expected a 17-class histogram and two first moments')
    n,_,h,w = x.shape
    q = x[:,:17]
    moment = x[:,17:].reshape(n,2,17,h,w)
    offset = torch.where(q[:,None]>0, moment/q[:,None].clamp_min(1.e-8), 0.)
    return q, offset.permute(0,3,4,1,2)


def external_input(model, pack, index, device, probe='clean'):
    q = pack['segs'][index].to(device).float()
    if model.student:
        q = pv7.mapped_cityscapes(q)
    if model.variant in LAYOUT_STUDENTS:
        layout = pack['layout'][index].to(device)
        if probe in ('reverse_xy','zero_xy'):
            layout = -layout if probe == 'reverse_xy' else torch.zeros_like(layout)
            probe = 'clean'
        q = pack_prior(q, layout)
    return _corrupt_val_seg(q.reshape(-1,17,*q.shape[2:]),probe).reshape_as(q)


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
        self.student = variant in STUDENT_VARIANTS
        self.requires_prior = not self.student or variant in PRIOR_INPUTS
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
        elif variant in ('Real_PriorOcc_v6_C', 'Real_PriorOcc_v61'):
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            self.lifter = pv7.JointEnergyLifterV7(64, C_SEM, D_BINS, rank=2)
            self.lifter.visual_marginal = False  # retain the v6 depth equation
            self.fused = variant == 'Real_PriorOcc_v61'
            self.net = pv6.PriorOccV6UnifiedNet(
                64, 4, 32, 64, NZ, C_OCC, True, True, True, True, 0.01, self.vbasis,
            )
        elif variant in ('Real_PriorOcc_v7_Unified', 'Real_v7_coupled', 'Real_v74_loss_only') + WEIGHTED_VARIANTS:
            self.vbasis = pv6.LearnableVerticalBasis(4, NZ, (-1.0, 5.4))
            cls = pv7.QuantileLifterV7 if variant in QUANTILE_VARIANTS else pv7.JointEnergyLifterV7
            if variant in DENSITY_STUDENTS:
                cls = pv7.DensityRatioLifter
            if variant in GROUND_STUDENTS[:-1]:
                cls = ground_ray.GroundLifter
            self.lifter = cls(64, C_SEM, D_BINS, rank=2)
            if variant in DENSITY_STUDENTS:
                self.lifter.locked = variant == 'Real_v87_locked'
            if self.student:
                del self.lifter.w_a, self.lifter.b_a, self.lifter.beta_p
            if variant == 'Real_v74_independent':
                self.lifter.assignment = 'independent'
                self.lifter.j_scale.requires_grad_(False)
            self.lifter.visual_marginal = variant != 'Real_v7_coupled'
            self.net = pv7.PriorOccV7DecoupledNet(
                vis_dim=64, k_layers=4, c=32, out_c_geo=24, out_c_sem=40,
                nz=NZ, num_classes=C_OCC, use_sem_prior=True, use_bayesian_rev=not self.student,
                use_hi_detail=True, use_sparse_taylor=True, active_thresh=0.01, vbasis=self.vbasis,
                factorized=variant != 'Real_v7_coupled',
            )
            self.height_mode = {'Real_v90_height':'paired','Real_v90_independent':'independent'}.get(
                variant,'layers')
            self.net.early_semantics = variant in (EARLY_STUDENTS + SPLIT_STUDENTS + PNG_STUDENTS
                                                   + V9_TEACHER + NORMALIZED_STUDENTS)
            if variant in SPLIT_STUDENTS:
                self.net.split_semantics(variant.rsplit('_', 1)[1])
            elif variant in NORMALIZED_PRIORS + NORMALIZED_STUDENTS:
                self.net.split_semantics('both')
            if variant in HEIGHT_STUDENTS:
                self.calibration = calibrated.CalibratedPrior(variant.rsplit('_',1)[1], C_SEM)
            if variant in COLUMN_STUDENTS:
                self.net.column = column_semantics.ColumnSemanticReadout(variant.rsplit('_',1)[1],NZ)
            self.net.detach_early_input = variant=='Real_v93_detach'
            self.net.linear_height = self.height_mode!='layers'
            if variant in CAMERA_STUDENTS:
                # Keep initial shared parameters identical to Real_v90_early.
                self.net.early_semantics = True
                self.camera_head = nn.Conv2d(256, C_SEM, 1)
            if variant in SCALE_STUDENTS:
                self.net.early_semantics = True
                self.subcell = subcell.SubcellPrior(C_SEM,D_BINS)
        else:
            raise ValueError(variant)

    def forward(self, feat, pts_ego, *, external=None):
        """The direct v9.7 branches additionally require a mapped external prior."""
        if not self.student:
            raise ValueError('Use forward_frame for variants with external inputs')
        return self.forward_frame(feat, external, pts_ego)[0]

    def forward_frame(self, feat, seg_prob, pts_ego, prev_state=None, prev2cur=None,
                      return_aux=False, state_only=False, labels_only=False, batch_size=1):
        if batch_size != 1 and not self.student:
            raise ValueError('Batch support here requires a student with external temporal readout')
        external = None
        if self.variant in PRIOR_INPUTS:
            if seg_prob is None:
                raise ValueError('Expected external 2D prior. Supply zeros for the missing-prior control')
            external, seg_prob = seg_prob, None
        if self.student and (seg_prob is not None or prev_state is not None or prev2cur is not None or state_only):
            raise ValueError('Single-frame student accepts features and frustum only')
        if labels_only and (self.training or return_aux or state_only or
                            not isinstance(getattr(self, 'net', None), pv7.PriorOccV7DecoupledNet)):
            raise ValueError('Label-only mode is for v7 inference')
        if self.variant in SCALE_STUDENTS:
            if not isinstance(feat,tuple) or len(feat)!=3:
                raise ValueError('Need FPN and both shared RGB feature maps')
            feat,fine,coarse = feat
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
        if self.variant in HEIGHT_STUDENTS:
            d_prob,u_flat,v_flat = self.calibration(pts_ego,d_prob,s_vis_log,u_flat,v_flat)
        if self.variant in GROUND_STUDENTS[:-1]:
            d_prob,u_flat,v_flat = self.lifter.condition(
                pts_ego,d_prob,s_vis_log,u_flat,v_flat,self.variant.rsplit('_',1)[1])
        if self.variant=='Real_v115_simple':
            r = ground_ray.ratio(d_prob,ground_ray.likelihood(pts_ego))
            d_prob = ground_ray.distribute(d_prob,s_vis_log,r)
        hist_w = warp_bev_se3(prev_state.detach(), prev2cur) if (prev_state is not None and prev2cur is not None) else None
        if self.variant in ('Real_PriorOcc_v6_C', 'Real_PriorOcc_v61'):
            bev_vis, state = pv6.lift_learned_layered_k4(
                pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG,
                lifter_pack=(s_vis_log, alpha, u_flat, v_flat, self.lifter), use_prior=True,
                fused=self.fused,
            )
            if state_only:
                return state.detach()
            if self.training and return_aux:
                logits, aux = self.net(bev_vis, state, hist_layered=hist_w, return_aux=True)
                aux['s_vis_log'] = s_vis_log
                return logits, d_prob, aux, state.detach()
            return self.net(bev_vis, state, hist_layered=hist_w, return_aux=False), d_prob, None, state.detach()

        landing = None
        if self.variant in LAYOUT_STUDENTS:
            external, centres = unpack_prior(external)
            du, dv = pv7.layout_factors(d_prob, centres)
            u_flat = torch.cat((u_flat, du), 1)
            v_flat = torch.cat((v_flat, dv), 1)
        if self.variant in SCALE_STUDENTS:
            classes,ownership = self.subcell(fine,coarse)
            probe = getattr(self,'subcell_probe','clean')
            intervention = getattr(self, 'landing_probe', 'clean')
            if intervention != 'clean':
                if self.training or probe != 'clean':
                    raise ValueError('Isolate the frozen-weight landing probe')
                def landing(live):
                    return subcell.landing_offset(pts_ego,d_prob,ownership,live,intervention)
            prior_logits = classes
            if probe=='view_shift':
                prior_logits = subcell.shift_views(classes,batch_size)
            elif probe=='global_sem_wrong':
                prior_logits = classes.roll(5,2)
            elif probe not in ('clean','sem_off','zero_match','reverse_match','mean_match','centered_match'):
                raise ValueError('Unknown subcell intervention')
            q = prior_logits.float().softmax(2).mean(1)
            anchor = s_vis_log if probe=='sem_off' else pv7.prior_anchor(s_vis_log,q,learned=True)
            if self.variant!='Real_v101_pooled' and probe not in ('sem_off','zero_match'):
                linked = prior_logits.flip(1) if probe=='reverse_match' else prior_logits
                du,dv = subcell.factors(linked,ownership)
                if probe in ('mean_match','centered_match'):
                    du = subcell.depth_component(du,d_prob,probe)
                u_flat = torch.cat((u_flat,du),1)
                v_flat = torch.cat((v_flat,dv),1)
        elif self.variant in CAMERA_STUDENTS:
            # Before compression into the 64-channel depth context. The map
            # comes only from the six RGB features, never from a file.
            camera_logits = self.camera_head(feat.float())
            q = camera_logits.float().softmax(1)
            transform = getattr(self,'camera_transform',None)
            if transform is not None:
                q = transform(q)
            anchor = pv7.prior_anchor(s_vis_log,q,learned=True)
        else:
            anchor = s_vis_log if external is None else pv7.prior_anchor(s_vis_log, external)
        context_delta = None
        if self.variant in VISUAL_STUDENTS:
            context_delta = visual_transport.make_query(
                self.variant.rsplit('_',1)[1],d_prob,u_flat,v_flat,self.lifter)
        # Real_PriorOcc_v7_Unified (fused 2-op 71-ch lift + decoupled geo/sem single-pass!)
        bev_vis, state = pv7.lift_compact_v7(
            pts_ego, d_prob, ctx, seg_prob, self.vbasis, GRID_CFG,
            lifter_pack=(anchor, alpha, u_flat, v_flat, self.lifter), use_prior=True, batch_size=batch_size,
            height_mode=self.height_mode, live_transform=getattr(self,'live_transform',None), landing=landing,
            context_delta=context_delta,
            beam=(partial(beam_transport.allocate,self.variant.rsplit('_',1)[1])
                  if self.variant in BEAM_STUDENTS else None),
        )
        if state_only:
            return state.detach()
        history = None if self.student else state.detach()
        if labels_only:
            return self.net.predict_labels(bev_vis, state, hist_compact=hist_w), d_prob, None, history
        if self.training and return_aux:
            code = getattr(self,'training_view',0)
            if code:
                if not self.student or hist_w is not None or self.requires_prior:
                    raise ValueError('BEV augmentation requires a single-frame RGB student')
                logits,aux = bev_orientation.in_frame(self.net,bev_vis,state,code)
            else:
                logits, aux = self.net(bev_vis, state, hist_compact=hist_w, return_aux=True)
            aux['s_vis_log'] = s_vis_log
            if self.variant in EDGE_STUDENTS:
                aux['visual_depth'] = d_log
            if self.variant in CAMERA_STUDENTS:
                aux['camera_logits'] = camera_logits
            if self.variant in SCALE_STUDENTS:
                aux['subcell'] = classes,ownership
            if self.variant in JOINT_VARIANTS:
                aux['joint'] = (anchor, alpha, u_flat, v_flat, self.lifter)
            return logits, d_prob, aux, history
        return self.net(bev_vis, state, hist_compact=hist_w, return_aux=False), d_prob, None, history


def reliability_targets(logits, labels, visible, augmentation, *, half):
    """Target only visible VRU pillars, at the gate's actual resolution."""
    if augmentation in ('global', 'off'):
        return torch.zeros_like(logits)
    target = torch.full_like(logits, 0.95)
    if augmentation == 'local_vru':
        vru = visible & ((labels == 2) | (labels == 6) | (labels == 7))
        pillars = vru.any(-1).transpose(1, 2).unsqueeze(1)
        if half:
            pillars = F.max_pool2d(pillars.float(), 2, ceil_mode=True).bool()
        target.masked_fill_(pillars, 0.)
    return target


def occupied_weights(labels, masks, train_ids):
    """Inverse cube-root frequencies. Preserve mean occupied weight and free weight."""
    counts = torch.zeros(C_OCC, dtype=torch.float64)
    for i in train_ids:
        counts += torch.bincount(labels[i][masks[i]].long(), minlength=C_OCC)
    occupied = counts[:-1]
    weights = (occupied.mean() / occupied.clamp_min(1)).pow(1/3).clamp(.6, 3.)
    weights *= occupied.sum() / (occupied * weights).sum().clamp_min(1e-8)
    return torch.cat((weights, weights.new_ones(1))).float()


def conditional_log_iou(logits, labels):
    """Log soft IoU of classes given occupancy, on visible voxels of one frame.

    The factorized decoder already returns log p(c|occupied) before its last
    column. The free logit has no direct gradient from this term. Empty frames
    contribute zero. Use gather and scatter instead of a dense one-hot volume.
    """
    classes = logits.shape[-1] - 1
    occupied = (labels >= 0) & (labels < classes)
    target = labels[occupied].long()
    p = logits[occupied, :classes].float().exp()
    hits = p.gather(1, target[:, None]).flatten()
    tp = p.new_zeros(classes).scatter_add_(0, target, hits)
    gt = p.new_zeros(classes).scatter_add_(0, target, torch.ones_like(hits))
    union = gt + p.sum(0) - tp
    present = (gt > 0).float()
    loss = union.clamp_min(1.).log() - tp.clamp_min(1e-12).log()
    return (present * loss).sum() / present.sum().clamp_min(1.)


def geometry_log_iou(logits,labels,variant):
    """Train the free decision at the same margin used for deployed MAP.

    Hold class probabilities fixed for this derivative. The conditional IoU
    term still trains the semantic scores on visible occupied voxels. Both
    routes share the upstream representation. The binary control assigns
    identical credit to all occupied classes. The credit variant distributes
    false positives by class and weights recoverable true positives by q.
    """
    if variant not in GEOMETRY_STUDENTS:
        raise ValueError(variant)
    c = logits.shape[-1]-1
    valid = (labels>=0)&(labels<=c)
    labels = labels[valid].long()
    x = logits[valid].float()
    semantic = x[:,:c].detach()
    gate = torch.sigmoid(semantic.amax(-1)-x[:,c])
    occupied = labels<c
    if variant=='Real_v95_binary':
        tp = gate[occupied].sum()
        union = occupied.float().sum()+gate[~occupied].sum()
        return (union.clamp_min(1.).log()-tp.clamp_min(1.e-12).log())*(occupied.any().float())
    target = labels[occupied]
    prob = semantic.exp()
    matched = prob[occupied].gather(1,target[:,None]).squeeze(1)
    tp = gate.new_zeros(c).scatter_add_(0,target,gate[occupied]*matched)
    gt = gate.new_zeros(c).scatter_add_(0,target,torch.ones_like(matched))
    union = gt+prob.T.mv(gate)-tp
    present = gt>0
    values = union.clamp_min(1.).log()-tp.clamp_min(1.e-12).log()
    return (present*values).sum()/present.sum().clamp_min(1)


def joint_support_loss(dp, pts, pack, seg, clean, labels, mask, weights, grid=GRID_CFG):
    """Negative log of matched joint mass per (ray, class), scene-major cameras.

    A mixed pixel may own several classes. For each, integrate over visible GT
    bins of that class before taking logs, so multiple matching bins do not
    duplicate the target. Only query conditionals on those sparse bins.
    """
    n, d, h, w = dp.shape
    hw = h * w
    with torch.no_grad():
        if n % labels.shape[0]:
            raise ValueError('Expected equal camera counts per scene')
        xyz = []
        valid = torch.ones_like(dp, dtype=torch.bool)
        for axis, key in enumerate('xyz'):
            origin, _, step = grid[key]
            idx = ((pts[..., axis] - origin) / step).floor().long()
            limit = labels.shape[axis + 1]
            valid &= (idx >= 0) & (idx < limit)
            xyz.append(idx.clamp(0, limit - 1))
        batch = torch.arange(n,device=dp.device)[:,None,None,None] // (n//labels.shape[0])
        target = labels[(batch,*xyz)]
        valid &= mask[(batch,*xyz)] & (target < C_SEM) & (target >= 0)
        cam, depth, y, x = valid.nonzero(as_tuple=True)
        cell = y * w + x
        pixel = cam * hw + cell
        cls = target[cam, depth, y, x].long()
        pair = pixel * C_SEM + cls
        support = dp.new_zeros(n * hw * C_SEM)
        support.index_fill_(0, pair, 1.)
        strength = clean.detach().float().permute(0, 2, 3, 1).reshape(-1, C_SEM)
        strength = strength * support.view_as(strength)
        strength = strength / strength.sum(-1, keepdim=True).clamp_min(1e-6)
        importance = (strength * weights[:C_SEM]).flatten()
    sv, a, u, v, lifter = pack
    if not pair.numel():
        return dp.sum() * 0
    q = lifter.compute_live_joint_q(sv, seg, a, u, v, cam, depth, pixel, cell, d, hw)
    mass = dp[cam, depth, y, x] * q.gather(1, cls[:, None]).squeeze(1)
    pooled = torch.zeros_like(importance).index_add_(0, pair, mass)
    return -(importance * (pooled + 1e-7).log()).sum() / importance.sum().clamp_min(1e-6)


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
        feat = frame_features(pack,idx,device,model.variant)
        seg = None
        if model.requires_prior:
            seg = external_input(model, pack, idx, device, q_mode)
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


MINI_FOLDS = (('scene-0103', 'scene-0916'), ('scene-0061', 'scene-0553'),
              ('scene-0655', 'scene-0796'), ('scene-0757', 'scene-1094'),
              ('scene-1077', 'scene-1100'))
MINI_SIZES = dict(zip(sorted(s for group in MINI_FOLDS for s in group),
                      (39, 40, 41, 41, 41, 40, 41, 41, 40, 40)))
# The installed nuScenes devkit puts these four mini scenes in full val.
# This extra protocol overlaps folds 0-2. It must never be pooled with them.
FULL_VAL_MINI = ('scene-0103', 'scene-0553', 'scene-0796', 'scene-0916')
VALIDATION_GROUPS = MINI_FOLDS + (FULL_VAL_MINI,)


def scene_split(names, fold):
    """Keep whole scenes together. Fold 0 is the original mini validation pair."""
    if fold not in range(len(VALIDATION_GROUPS)):
        raise ValueError('Unknown validation pair')
    if list(names) != [s for s, n in MINI_SIZES.items() for _ in range(n)]:
        raise ValueError('Unexpected scene order or frame counts')
    val = VALIDATION_GROUPS[fold]
    return ([i for i, s in enumerate(names) if s not in val],
            [i for i, s in enumerate(names) if s in val])


def checkpoint_metadata(checkpoint):
    """Bind weights to their original filename, including same-shaped variants."""
    meta = checkpoint.parent / 'run.json'
    if not meta.exists():
        return {}
    record = json.loads(meta.read_text())
    if 'checkpoints' in record:
        expected = record['checkpoints'].get(checkpoint.name)
        if not expected or expected != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
            raise ValueError('Checkpoint name or content differs from the training run')
    return record['args']


def verify_fold(checkpoint, fold=0):
    recorded = checkpoint_metadata(checkpoint).get('fold', 0)
    if recorded != fold:
        raise ValueError(f'Checkpoint has validation fold {recorded}, expected {fold}. Keep run.json with weights.')


def input_cache(cache, mmap=False):
    path = Path(cache)
    if path.name in ('v101_inputs.json','v101_rgb.json'):
        info = json.loads(path.read_text())
        if ('teacher' in info)!=(path.name=='v101_inputs.json'):
            raise ValueError('Use a clean deployment manifest without teacher labels')
        pack = torch.load(path.parent/info['cache'],map_location='cpu',weights_only=True,mmap=True)
        if 'segs' in pack or info['tokens']!=[Path(p).parent.name for p in pack['gt_paths']]:
            raise ValueError('Expected matched RGB features without PNG labels')
        file = path.parent/info['scales']
        frame_size = 6*(256*32*88+512*16*44)
        n = len(pack['gt_paths'])
        if file.stat().st_size!=info['scale_bytes'] or info['scale_bytes']!=n*frame_size*2:
            raise ValueError('Incomplete R50 feature file')
        pack['scales'] = torch.from_file(str(file),size=n*frame_size,dtype=torch.bfloat16).view(n,-1)
        pack['scale_sha256'] = info['scale_sha256']
        if 'teacher' in info:
            teacher = path.parent/info['teacher']
            if hashlib.sha256(teacher.read_bytes()).hexdigest()!=info['teacher_sha256']:
                raise ValueError('Teacher content changed')
            labels = torch.load(teacher,map_location='cpu',weights_only=True,mmap=True)
            if sorted(labels)!=info['train'] or sorted(labels)!=scene_split(pack['scenes'],5)[0]:
                raise ValueError('Teacher is restricted to train frames')
            pack['subcell_labels'] = labels
        return pack
    if path.name != 'v98_inputs.json':
        return torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    info = json.loads(path.read_text())
    pack = torch.load(path.parent / info['cache'], map_location='cpu', weights_only=True, mmap=mmap)
    extra = torch.load(path.parent / info['layout'], map_location='cpu', weights_only=True, mmap=mmap)
    if extra['tokens'] != [Path(p).parent.name for p in pack['gt_paths']]:
        raise ValueError('Mismatched spatial prior cache')
    pack['layout'] = extra['offsets']
    return pack


def verify_scales(pack):
    """Verify before reading cached activations, once per open dataset.

    RGB deployment generates activations itself and never consumes this file.
    """
    if not pack.get('_scales_verified',False):
        actual = hashlib.sha256(memoryview(pack['scales'].view(torch.int16).numpy())).hexdigest()
        if actual!=pack['scale_sha256']:
            raise ValueError('Mismatched RGB scale content')
        pack['_scales_verified'] = True


def frame_features(pack,i,device,variant):
    top = pack['feats'][i].to(device)
    if variant not in SCALE_STUDENTS:
        return top
    verify_scales(pack)
    x = pack['scales'][i].to(device)
    k = 6*256*32*88
    return top,x[:k].view(6,256,32,88),x[k:].view(6,512,16,44)


def load_mini(cache, fold=0):
    pack = input_cache(cache)
    tr = (~pack['is_val']).nonzero().flatten().tolist()
    va = pack['is_val'].nonzero().flatten().tolist()
    train_scenes = {pack['scenes'][i] for i in tr}
    val_scenes = {pack['scenes'][i] for i in va}
    if (len(tr), len(va), len(train_scenes)) != (323, 81, 8) or train_scenes & val_scenes:
        raise ValueError('Unexpected train/validation counts or overlapping scenes')
    if val_scenes != {'scene-0103', 'scene-0916'} or len(set(pack['gt_paths'])) != 404:
        raise ValueError('Unexpected validation split or repeated samples')
    tr, va = scene_split(pack['scenes'], fold)
    if fold:
        pack['is_val'] = torch.zeros_like(pack['is_val'])
        pack['is_val'][va] = True
    labels, masks = [], []
    for scene, path in zip(pack['scenes'], pack['gt_paths']):
        if Path(path).parent.parent.name != scene:
            raise ValueError(f'Scene mismatch for {path}')
        with np.load(path) as gt:
            labels.append(torch.from_numpy(gt['semantics']))
            masks.append(torch.from_numpy(gt['mask_camera'].astype(bool)))
    return pack, tr, va, labels, masks


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pack, tr_ids, va_ids, gts_sem, gts_msk = load_mini(args.cache, args.fold)
    variants = args.variants
    orientation = getattr(args,'orientation',None)
    temporal = getattr(args,'temporal',None)
    online = getattr(args,'online',None)
    if temporal:
        if (args.fold!=5 or not args.save_dir or not online or online.exists() or
                not set(variants).issubset(NORMALIZED_STUDENTS+SPLIT_STUDENTS) or
                'segs' in pack or orientation):
            raise ValueError('Use a fold 5 RGB student with a fresh route directory')
        windows = temporal_credit.prepare(temporal,pack,tr_ids,gts_sem,gts_msk,device)
    elif online:
        raise ValueError('Online records require joint temporal training')
    if orientation and not set(variants).issubset(NORMALIZED_STUDENTS+SPLIT_STUDENTS):
        raise ValueError('Use the normalized, single-frame RGB student')
    city = bool(set(variants).intersection(CITY_TRAIN))
    if city:
        if args.fold!=5 or not set(variants).issubset(CITY_STUDENTS[:1]+TRAIN_AUX) or 'segs' in pack:
            raise ValueError('City teacher requires fold 5 and the RGB-only feature cache')
        city_data, city_digest = city_supervision.load(args.city_teacher,tr_ids,pack['gt_paths'])
    first_surfaces = bool(set(variants).intersection(FIRST_STUDENTS))
    boundary = bool(set(variants).intersection(EDGE_STUDENTS))
    scales = bool(set(variants).intersection(SCALE_STUDENTS))
    if scales:
        if args.fold!=5 or not set(variants).issubset(SCALE_STUDENTS) or 'scales' not in pack:
            raise ValueError('Use paired scale variants on split 5')
        if set(variants).intersection(SCALE_TEACHER) and 'subcell_labels' not in pack:
            raise ValueError('Training teacher variants requires train-only labels')
        verify_scales(pack)
    elif set(variants).issubset(SURFACE_STUDENTS):
        pack.pop('segs', None)
    elif 'segs' not in pack:
        raise ValueError('Legacy training variants need an offline segmentation cache')
    weights = occupied_weights(gts_sem, gts_msk, tr_ids).to(device) if any(
        v in WEIGHTED_VARIANTS for v in variants) else None
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    if args.csv.exists():
        raise FileExistsError(f'Choose an unused --csv path: {args.csv}')
    curve = getattr(args, 'curve', None)
    if curve:
        if curve.resolve() == args.csv.resolve():
            raise ValueError('Use a separate curve CSV')
        curve.parent.mkdir(parents=True, exist_ok=True)
        with curve.open('x', newline='') as f:
            csv.writer(f, lineterminator='\n').writerow(
                ('model','seed','epoch','updates','train_s','eval_s','miou17','geo','ped'))
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=False)
        sources = [__file__, pv6.__file__, pv7.__file__, surface.__file__]
        if orientation:
            sources.append(bev_orientation.__file__)
        if temporal:
            from tools.eval import forecast_paths
            sources.extend([temporal_credit.__file__,forecast_paths.__file__,
                            forecast_paths.ego_motion.__file__,forecast_paths.tr.fc.__file__])
        if set(variants).intersection(HEIGHT_STUDENTS):
            sources.append(calibrated.__file__)
        if set(variants).intersection(GROUND_STUDENTS):
            sources.append(ground_ray.__file__)
        if set(variants).intersection(COLUMN_STUDENTS):
            sources.append(column_semantics.__file__)
        if set(variants).intersection(VISUAL_STUDENTS):
            sources.append(visual_transport.__file__)
        if set(variants).intersection(BEAM_STUDENTS):
            sources.append(beam_transport.__file__)
        if set(variants).intersection(RESPONSE_STUDENTS):
            sources.append(teacher_response.__file__)
        if set(variants).intersection(MEMBER_STUDENTS):
            sources.append(teacher_members.__file__)
        if set(variants).intersection(PROXY_STUDENTS):
            sources.append(physical_surface.__file__)
        if set(variants).intersection(ORDER_STUDENTS):
            sources.extend([city_supervision.__file__,foreground_transfer.__file__,foreground_order.__file__])
        if scales:
            sources.append(subcell.__file__)
        if first_surfaces:
            sources.append(first_surface_joint.__file__)
        if boundary:
            sources.append(edge_transport.__file__)
        if city:
            sources.extend([city_supervision.__file__,foreground_transfer.__file__])
        meta = dict(args=vars(args), checkpoints={}, argv=sys.argv, torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
                    numpy=np.__version__, python=sys.version, train=tr_ids, val=va_ids,
                    sources={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sources})
        if city:
            meta['teacher_cache_sha256'] = city_digest
            meta['teacher_sha256'] = json.loads(Path('experiment_reports/v106_teacher_cache.json').read_text())['teacher_sha256']
        (args.save_dir / 'run.json').write_text(json.dumps(meta, default=str, indent=2))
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

    train_pairs, surface_labels, quadrant_labels = {}, {}, {}
    proxies = {mode:{} for mode in ('both','global')
               if any(v in PROXY_STUDENTS[1:] and (v.endswith('_global')==(mode=='global'))
                      for v in variants)}
    boundary_pairs = {}
    if any(v in PAIR_VARIANTS for v in variants):
        for i in tr_ids:
            pts = make_frustum_ego(pack['s2e'][i], pack['K'][i], device)
            for key,items in proxies.items():
                y,m = physical_surface.proxy(gts_sem[i].to(device),gts_msk[i].to(device),
                                              rigid=key=='global')
                q,pairs = surface.surface_targets(pts,y,m,GRID_CFG)
                items[i] = (q.cpu(),pairs)
            if scales or first_surfaces or boundary:
                target,train_pairs[i],quadrant_labels[i] = surface.surface_targets(
                    pts,gts_sem[i].to(device),gts_msk[i].to(device),GRID_CFG,return_hits=True)
                surface_labels[i] = target.cpu()
                if boundary:
                    # Standalone geometry control needs no segmentation files.
                    soft = (city_data[i][1].to(device) if city else
                            target.new_zeros(len(target),19,2*FH,2*FW))
                    boundary_pairs[i] = edge_transport.pairs(*quadrant_labels[i],soft)
            elif any(v in SURFACE_STUDENTS + PNG_STUDENTS + V9_TEACHER for v in variants):
                target, train_pairs[i] = surface.surface_targets(
                    pts, gts_sem[i].to(device), gts_msk[i].to(device), GRID_CFG)
                surface_labels[i] = target.cpu()
            else:
                train_pairs[i] = surface.surface_pairs(pts, gts_sem[i].to(device), gts_msk[i].to(device), GRID_CFG)
        print('Training sub-ray pairs:', sum(len(p) for p in train_pairs.values()), flush=True)
        del pts
    if set(variants).intersection(RESPONSE_STUDENTS):
        tables = teacher_response.fit(surface_labels,city_data,pack['scenes'])
        tables = {scene:x.to(device) for scene,x in tables.items()}
        if args.save_dir:
            with (args.save_dir/'response.json').open('x') as stream:
                json.dump({s:t.tolist() for s,t in tables.items()},stream,allow_nan=False)
    raw_rows = []
    agg = {}
    seeds = tuple(range(args.first_seed, args.first_seed + args.n_seeds))
    for var in variants:
        modes = ('clean',) if var in STUDENT_VARIANTS and var not in PRIOR_INPUTS else ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off')
        proxy_mode = var.rsplit('_',1)[1] if var in PROXY_STUDENTS else 'plain'
        proxy_set = proxies.get('global' if proxy_mode=='global' else 'both',{})
        agg[var] = {qm: [] for qm in modes}
        ce_weights = weights if var in WEIGHTED_VARIANTS else None
        for sd in seeds:
            tv = time.perf_counter()
            torch.manual_seed(sd)
            random.seed(sd)
            np.random.seed(sd)
            rng = np.random.default_rng(sd)
            model = RealV7BenchModel(var, pack['depth_w'], pack['depth_b']).to(device)
            if orientation:
                views = bev_orientation.schedule(orientation,len(pack['scenes']),args.epochs,sd)
            n_params = sum(p.numel() for p in model.parameters())
            params = [dict(params=model.parameters())]
            if temporal:
                head = temporal_credit.make_head(device)
                params.append(dict(params=head.parameters(),lr=.003))
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_ids))

            model.train()
            train_seconds = 0.
            for ep in range(args.epochs):
                if curve and device == 'cuda':
                    torch.cuda.synchronize()
                epoch_start = time.perf_counter()
                for idx in rng.permutation(tr_ids):
                    if orientation:
                        model.training_view = int(views[ep,idx])
                    feat = frame_features(pack,idx,device,var)
                    seg_raw = surface_labels[idx] if var in SURFACE_STUDENTS + PNG_STUDENTS + SCALE_STUDENTS + V9_TEACHER else pack['segs'][idx].float()
                    png = pv7.mapped_cityscapes(pack['segs'][idx]) if var in PNG_STUDENTS + V9_TEACHER else None
                    aug_kind = 'clean'
                    # Consume the same RNG sequence even for non-augmented controls.
                    prior = png if var in PRIOR_INPUTS else seg_raw
                    if var in LAYOUT_STUDENTS:
                        prior = pack_prior(png, pack['layout'][idx])
                    seg_in, aug_kind = _augment_prior_train(prior.reshape(-1,17,*prior.shape[2:]), rng)
                    seg_in = seg_in.reshape_as(prior)
                    if not hasattr(model, 'lifter'):
                        seg_in, aug_kind = seg_raw, 'clean'
                    seg = seg_in.to(device) if model.requires_prior else None
                    lid_d = pack['lidar_d'][idx].to(device)
                    pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
                    gt_s = gts_sem[idx].to(device).unsqueeze(0)
                    gt_m = gts_msk[idx].to(device).unsqueeze(0)

                    prev_st = p2c = None
                    if hasattr(model, 'lifter') and not model.student and idx in prev_idx_of:
                        pid = prev_idx_of[idx]
                        with torch.no_grad():
                            prev_st = model.forward_frame(
                                pack['feats'][pid].to(device), pack['segs'][pid].float().to(device),
                                make_frustum_ego(pack['s2e'][pid], pack['K'][pid], device), state_only=True)
                        p2c = pack['prev2cur'][idx]

                    logits, d_prob, aux, _ = model.forward_frame(
                        feat, seg, pts, prev_state=prev_st, prev2cur=p2c, return_aux=True)
                    visible_logits, targets = logits[gt_m].float(), gt_s[gt_m].long()
                    loss = F.cross_entropy(visible_logits, targets, weight=ce_weights)
                    if var in CONDITIONAL_VARIANTS:
                        loss = loss + conditional_log_iou(visible_logits, targets)
                    if var in GEOMETRY_STUDENTS:
                        loss = loss + geometry_log_iou(visible_logits,targets,var)
                    del visible_logits, targets
                    loss = loss + 0.5 * _depth_loss(d_prob, lid_d)
                    if var in PAIR_VARIANTS:
                        pair_target = (proxy_set[idx][1] if proxy_mode in physical_surface.SURFACE
                                       else train_pairs[idx])
                        loss = loss + .2 * surface.pair_loss(aux['joint'], pair_target, D_BINS, FH * FW)
                    if var in FIRST_STUDENTS:
                        loss = loss + .2 * first_surface_joint.loss(
                            d_prob, aux.pop('joint'), quadrant_labels[idx], ce_weights, var.rsplit('_',1)[1])
                    elif var in JOINT_VARIANTS:
                        support, y, m = seg_raw, gt_s, gt_m
                        if proxy_mode in physical_surface.MASS:
                            support = proxy_set[idx][0]
                            y,m = physical_surface.targets(proxy_mode,gt_s,gt_m,kind='mass')
                        loss = loss + 0.2 * joint_support_loss(
                            d_prob, pts, aux.pop('joint'), None if model.student else seg,
                            support.to(device), y, m, ce_weights)

                    if var == 'Real_PriorOcc_v33' and aux is not None:
                        loss = loss + sum(model.uninet.compute_aux_losses(aux, gt_s, gt_m).values())
                    elif model.student:
                        sv = aux['s_vis_log']
                        loss = loss + model.net.compute_pvg_loss(aux['p_vg_log'], gt_s, gt_m, weight=.25)
                        classification = png if var in PNG_TARGETS else seg_raw
                        if proxy_mode in physical_surface.SURFACE:
                            classification = proxy_set[idx][0]
                        loss = loss + model.lifter.vis_2d_ce_loss(sv, classification.to(device), weight=.25)
                        if var in V9_TEACHER:
                            loss = loss + .25 * pv7.teacher_loss(
                                sv, seg_raw.to(device), png.to(device), var.rsplit('_',1)[1])
                        if var in CITY_STUDENTS[1:]:
                            loss = loss + .25 * city_supervision.loss(
                                sv, city_data[int(idx)], var.rsplit('_',1)[1])
                        if var in FOREGROUND_STUDENTS + MEMBER_STUDENTS:
                            q = city_supervision.distribution(city_data[int(idx)][0].to(device))
                            loss = loss + .25 * foreground_transfer.loss(
                                sv,q,seg_raw.to(device),'both' if var in COLUMN_STUDENTS + MEMBER_STUDENTS
                                else var.rsplit('_',1)[1])
                        if var in MEMBER_STUDENTS:
                            loss = loss + .25 * teacher_members.loss(
                                sv,city_data[int(idx)],seg_raw.to(device),var.rsplit('_',1)[1])
                        if var in RESPONSE_STUDENTS:
                            q = city_supervision.distribution(city_data[int(idx)][0].to(device))
                            table = tables[pack['scenes'][int(idx)]]
                            loss = loss + .25 * teacher_response.loss(
                                sv,q,seg_raw.to(device),table,var.rsplit('_',1)[1])
                        if var in EDGE_STUDENTS:
                            loss = loss + .2 * edge_transport.loss(
                                d_prob, boundary_pairs[idx], var.rsplit('_',1)[1],aux.pop('visual_depth'))
                        if var in ORDER_STUDENTS:
                            loss = loss + .25 * foreground_order.loss(
                                sv,seg_raw.to(device),var.rsplit('_',1)[1])
                        if var in CAMERA_STUDENTS:
                            camera = pv7.camera_target(seg_raw,png,var.rsplit('_',1)[1])
                            loss = loss + model.lifter.vis_2d_ce_loss(aux['camera_logits'],camera.to(device),weight=.25)
                        if scales:
                            labels = pack['subcell_labels'][int(idx)].to(device) if var in SCALE_TEACHER else None
                            ce,assign = subcell.supervision(*aux['subcell'],quadrant_labels[idx],labels)
                            loss = loss + .25*ce + .2*assign
                        loss = loss + pv6.ray_project_3d_to_2d_geo_corr_loss(sv, logits, d_prob, pts, GRID_CFG, weight=.15)
                    elif hasattr(model, 'lifter') and aux is not None:
                        sv = aux.pop('s_vis_log', None)
                        half = 'w_pil_h' in aux
                        if half:
                            loss = loss + model.net.compute_pvg_loss(aux['p_vg_log'], gt_s, gt_m, weight=0.25)
                        else:
                            loss = loss + model.net.compute_aux_losses(aux, gt_s, gt_m)['loss_v6_pvg']
                        t_sc = 0.0 if aug_kind in ('global', 'off') else 0.95
                        l_sc = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], t_sc))
                        rl = aux['r_loc_logit']
                        if var == 'Real_PriorOcc_v6_C':
                            t_lc = torch.full_like(rl, 0.25 if aug_kind == 'local_vru' else t_sc)
                        else:
                            t_lc = reliability_targets(rl, gt_s, gt_m, aug_kind, half=half)
                            loss = loss + model.lifter.vis_2d_ce_loss(sv, seg_raw.to(device), weight=0.25)
                        l_lc = pv6._balanced_bce(rl, t_lc, aux['w_pil_h' if half else 'w_pil'] > 0.05)
                        loss = loss + 0.25 * 0.5 * (l_sc + l_lc)
                        loss = loss + pv6.ray_project_3d_to_2d_geo_corr_loss(sv, logits, d_prob, pts, GRID_CFG, weight=0.15)

                    if temporal and idx in windows:
                        loss = loss + .25*temporal_credit.loss(
                            head,temporal,model,pack,idx,logits,windows[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss in {var} sd={sd} ep={ep} idx={idx}')
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    if temporal and idx in windows:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
                    opt.step()
                    sched.step()
                if curve:
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    eval_start = time.perf_counter()
                    train_seconds += eval_start - epoch_start
                    # Diagnostic only. Keep the training order, RNG, and final checkpoint rule.
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == 'cuda' else []):
                        _, geo, ious, _, _ = evaluate_real(model, pack, va_ids, gts_sem, gts_msk, 'clean', device)
                    model.train()
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    eval_seconds = time.perf_counter() - eval_start
                    with curve.open('a', newline='') as f:
                        csv.writer(f, lineterminator='\n').writerow(
                            (var, sd, ep+1, (ep+1)*len(tr_ids), train_seconds, eval_seconds,
                             float(ious[:C_SEM].mean()), geo, float(ious[7])))
                print(f'{var} seed={sd} epoch={ep+1} elapsed={time.perf_counter()-tv:.1f}s', flush=True)
            if args.save_dir:
                ckpt = args.save_dir / f'{var}_{sd}.pth'
                torch.save(model.state_dict(), ckpt)
                if temporal:
                    temporal_credit.save(head,pack,windows,var,sd,args.epochs,temporal,ckpt,online)
                meta['checkpoints'][ckpt.name] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                tmp = args.save_dir / 'run.json.tmp'
                tmp.write_text(json.dumps(meta,default=str,indent=2))
                tmp.replace(args.save_dir / 'run.json')
            del logits, d_prob, aux, loss, opt, sched, prev_st
            model.zero_grad(set_to_none=True)
            print(f'[{var}] seed={sd} trained {args.epochs}ep in {time.perf_counter()-tv:.1f}s', flush=True)
            for qm in modes:
                miou, geo, ious, ms, vram = evaluate_real(model, pack, va_ids, gts_sem, gts_msk, qm, device, measure_timing=(qm == 'clean' and device == 'cuda'))
                agg[var][qm].append((miou, geo, ious, ms, vram, n_params))
                raw_rows.append([qm, var, sd, n_params, f'{miou:.3f}', f'{geo:.2f}',
                                 f'{ious[11]:.2f}', f'{ious[13]:.2f}', f'{ious[4]:.2f}', f'{ious[10]:.2f}',
                                 f'{ious[7]:.2f}', f'{ious[6]:.2f}', f'{ious[2]:.2f}', f'{ious[15]:.2f}', f'{ious[16]:.2f}',
                                 '' if math.isnan(ms) else f'{ms:.2f}', '' if math.isnan(vram) else f'{vram:.1f}',
                                 f'{float(ious[:C_SEM].mean()):.6f}'])

        print(f'--- {args.n_seeds}-SEED MEAN: {var} ---', flush=True)
        for qm in modes:
            rs = agg[var][qm]
            mm = float(np.mean([r[0] for r in rs]))
            mg = float(np.mean([r[1] for r in rs]))
            mi = np.mean([r[2] for r in rs], axis=0)
            ms0, vr0, np0 = rs[0][3], rs[0][4], rs[0][5]
            t_str = f'  ms={ms0:5.2f} vram={vr0:4.0f}MiB' if not math.isnan(ms0) else ''
            print(f'[REAL-V7-MEAN] {qm:16s} {var:24s} p={np0:7,}  mIoU={mm:5.2f}  miou17={mi[:C_SEM].mean():.4f}  Geo={mg:5.2f}  '
                  f'road={mi[11]:5.2f} walk={mi[13]:5.2f} car={mi[4]:5.2f} trk={mi[10]:5.2f} '
                  f'ped={mi[7]:5.2f} wall={mi[15]:5.2f} veg={mi[16]:5.2f}{t_str}', flush=True)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['q_mode', 'model', 'seed', 'params', 'miou', 'geo_iou', 'road', 'sidewalk',
                    'car', 'truck', 'pedestrian', 'motorcycle', 'bicycle', 'wall', 'vegetation',
                    'infer_ms', 'peak_vram_mib','miou17'])
        w.writerows(raw_rows)
    print(f'[real-v7] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--n-seeds', type=int, default=2)
    ap.add_argument('--first-seed', type=int, default=0)
    ap.add_argument('--cache', type=Path, default=CACHE_FILE)
    ap.add_argument('--fold', type=int, choices=range(len(VALIDATION_GROUPS)), default=0,
                    help='0 original mini, 1-4 other mini pairs, 5 full-train/full-val intersection with mini')
    ap.add_argument('--save-dir', type=Path)
    ap.add_argument('--variants', nargs='+', default=['Real_Baseline_LSS', 'Real_PriorOcc_v33',
                    'Real_PriorOcc_v6_C', 'Real_v7_coupled', 'Real_PriorOcc_v7_Unified'])
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/real_nuscenes_v7_repaired.csv'))
    ap.add_argument('--curve', type=Path, help='Record clean validation after each whole epoch')
    ap.add_argument('--city-teacher', type=Path, default=Path('work_dirs/v106_teacher.pt'))
    ap.add_argument('--orientation',choices=bev_orientation.MODES)
    ap.add_argument('--temporal',choices=temporal_credit.MODES)
    ap.add_argument('--online',type=Path,help='Save the jointly trained forecast readouts')
    args = ap.parse_args()
    run(args)
