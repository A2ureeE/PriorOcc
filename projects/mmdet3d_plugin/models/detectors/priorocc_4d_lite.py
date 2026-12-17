"""Single-path, camera-only inference for the three-frame PriorOcc model."""
import torch
from mmdet3d.models import DETECTORS

from .bevdet_occ import BEVDepth4DOCC
from ..model_utils.ego_residual import EgoResidualPredictor, change_weights
from ..model_utils.semantic_injector import semantic_ce
from ..model_utils.prior_supervision import (
    MOBILE, alignment_loss, mobile_columns, static_surface_loss, surface_ce,
    surface_guards, transport_loss)


@DETECTORS.register_module()
class PriorOcc4DLite(BEVDepth4DOCC):
    """Pre-lift semantic injection with a shared 3D and 4D decoder."""

    def __init__(self, use_ego=True, direct_prior=True, change_extra=0.,
                 track_gain=0., damped=False, class_history=True, surface_labels=False,
                 align_weight=0., transport_weight=0., static_weight=0.,
                 hole_weight=0., free_weight=0.,
                 future_loss_weights=(1., 0.7, 0.5), **kwargs):
        kwargs.pop('use_language_self_gating', None)
        kwargs.pop('language_self_gating', None)
        super().__init__(**kwargs)
        if not 0 <= track_gain <= 1 or (track_gain and not direct_prior):
            raise ValueError('Track proposals require direct_prior and 0 <= track_gain <= 1')
        self.direct_prior = direct_prior
        self.change_extra = change_extra
        self.surface_labels = surface_labels
        self.align_weight = align_weight
        self.static_weight = static_weight
        self.hole_weight = hole_weight
        self.free_weight = free_weight
        if min(hole_weight, free_weight) < 0 or (
                (hole_weight or free_weight) and not (direct_prior and surface_labels)):
            raise ValueError('Surface guards require nonnegative weights and measured priors')
        self.transport_weight = transport_weight
        if not direct_prior and (align_weight or transport_weight or static_weight):
            raise ValueError('Prior alignment requires direct_prior during training')
        self.future_loss_weights = future_loss_weights
        self.horizons_sec = [1., 2., 3.]
        if (self.num_frame != 3 or not self.with_prev or self.upsample or
                not self.align_after_view_transfromation or self.pre_process or
                self.semantic_injector is None or len(future_loss_weights) != 3):
            raise ValueError('Lite expects three aligned frames with a 2D prior')
        grid = self.img_view_transformer.grid_config
        if (grid['x'] != grid['y'] or grid['x'][0] != -grid['x'][1] or
                not self.img_view_transformer.collapse_z or
                round((grid['z'][1] - grid['z'][0]) / grid['z'][2]) != 1):
            raise ValueError('Lite requires a centred square BEV with one Z bin')
        self.forecaster = EgoResidualPredictor(
            channels=self.occ_head.in_dim,
            output_channels=self.occ_head.Dz * self.occ_head.num_classes,
            prior_classes=self.semantic_injector.num_classes,
            cell_size=grid['x'][2], use_ego=use_ego, track_gain=track_gain,
            damped=damped, class_history=class_history)

    def _encode(self, inputs, image_window=None):
        imgs, sensors, poses, intrinsics, rots, trans, bda, _ = self.prepare_inputs(inputs)
        vt = self.img_view_transformer
        features, priors = [], []
        for i, image in enumerate(imgs):
            # Never bypass the front-end prior, including in the ablation.
            if image_window is None:
                x, _ = self.image_encoder(image)
                flat, seg, raw = self.semantic_injector(x.flatten(0, 1), return_raw=True)
                fused = flat.reshape_as(x)
            else:
                fused, seg = image_window.encode(self, image, i)
                raw = seg  # evaluation only
            geometry = [sensors[0], poses[0], intrinsics[i], rots[i], trans[i], bda]
            view = [fused, *geometry, vt.get_mlp_input(*geometry)]
            # Only the sparse trajectory proposal needs the intermediate frame.
            joint = self.direct_prior and (i in (0, 2) or self.forecaster.track_gain > 0)
            lifted, depth, _ = vt(view, sem_logits=seg, pool_semantics=joint)
            if i == 0:
                key_depth, key_seg = depth, raw
            else:
                lifted = self.shift_feature(lifted, [sensors[0], sensors[i]], bda)
            features.append(lifted[:, :vt.out_channels])
            if joint:
                mass = lifted[:, vt.out_channels:]
                # Sum of all class masses is the visibility. Suppress weak
                # observations instead of amplifying nearly empty cells.
                priors.append(mass / mass.sum(1, keepdim=True).clamp_min(1.0))

        bev = self.bev_encoder(torch.cat(features, dim=1))
        if not self.direct_prior:
            empty = bev.new_zeros(bev.size(0), key_seg.size(1), *bev.shape[-2:])
            priors = [empty, empty]
        motion_inputs = (priors, poses[2][:, 0], poses[0][:, 0], bda)
        return bev, key_depth, key_seg, motion_inputs

    def forward_train(self, points=None, img_metas=None, img_inputs=None,
                      **kwargs):
        bev, depth, seg, motion = self._encode(img_inputs)
        logits = self.occ_head(bev)
        losses = self.occ_head.loss(
            logits, kwargs['voxel_semantics'], kwargs['mask_camera'])
        if 'gt_depth' in kwargs:
            losses['loss_depth'] = self.img_view_transformer.get_depth_loss(
                kwargs['gt_depth'], depth)
        # Only supervise the key image. Gradients to both history frames
        # still flow through the joint temporal BEV encoder.
        if self.surface_labels:
            seg_cfg = self.semantic_injector.loss_2d_seg or {}
            losses['loss_2d_seg'] = seg_cfg.get('loss_weight', 1.) * surface_ce(
                seg, kwargs['gt_surface'], kwargs['gt_semantic_2d_history'][:, 0])
            losses['surface_coverage'] = (kwargs['gt_surface'] != 255).float().mean()
        elif 'gt_semantic_2d_history' in kwargs:
            losses.update(semantic_ce(self.semantic_injector, seg,
                                      kwargs['gt_semantic_2d_history'][:, 0]))
        if self.align_weight or self.transport_weight:
            # This is the actual depth-weighted, camera-derived class mass,
            # before concatenation with the learned BEV or any residual.
            evidence = motion[0][0][:, list(MOBILE)].float()
            target, visible = mobile_columns(kwargs['voxel_semantics'],
                                             kwargs['mask_camera'])
            present = target.bool().flatten(2).any(-1)
            if self.align_weight:
                losses['loss_prior_current'] = self.align_weight * alignment_loss(
                    evidence, target, visible, present)
        if self.static_weight:
            losses['loss_prior_static'] = self.static_weight * static_surface_loss(
                seg, logits, kwargs['gt_surface'], kwargs['gt_surface_index'])
        if self.hole_weight or self.free_weight:
            losses.update(surface_guards(
                seg, logits, kwargs['voxel_semantics'], kwargs['mask_camera'],
                kwargs['gt_surface'], kwargs['gt_surface_index'],
                kwargs.get('gt_free_index'), self.hole_weight, self.free_weight))
        weights = change_weights(
            img_inputs, kwargs['voxel_semantics'], kwargs['mask_camera'],
            kwargs['future_voxel_semantics'], self.forecaster.cell_size,
            self.change_extra)
        self.occ_head.dynamic_boost_active = True
        try:
            forecasts = self.forecaster(bev, logits, *motion, return_grid=True)
            for k, (future, grid) in enumerate(forecasts):
                if self.transport_weight:
                    align = transport_loss(
                        evidence, grid, kwargs['future_voxel_semantics'][:, k],
                        kwargs['future_mask_camera'][:, k], present)
                    losses[f'loss_prior_{k+1}s'] = (
                        self.transport_weight * align / len(self.horizons_sec))
                loss = self.occ_head.loss(
                    future, kwargs['future_voxel_semantics'][:, k],
                    kwargs['future_mask_camera'][:, k],
                    voxel_weights=None if weights is None else weights[k])
                losses[f'loss_occ_future_{k+1}s'] = (
                    self.future_loss_weights[k] * loss['loss_occ'])
        finally:
            self.occ_head.dynamic_boost_active = False
        return losses

    def simple_test(self, points, img_metas, img=None, rescale=False, **kwargs):
        bev, _, _, motion = self._encode(img, kwargs.get("image_window"))
        # Class ranking is identical without softmax. Transfer all four
        # uint8 volumes in one copy after the last GPU operation.
        logits = self.occ_head(bev)
        labels = [logits.argmax(-1).to(torch.uint8)]
        for future in self.forecaster(bev, logits, *motion):
            labels.append(future.argmax(-1).to(torch.uint8))
        result = torch.stack(labels).cpu().numpy()
        return dict(occ_current=list(result[0]),
                    occ_future=[list(frame) for frame in result[1:]],
                    horizons_sec=self.horizons_sec)
