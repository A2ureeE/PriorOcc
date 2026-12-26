"""Frame-local semantic projection and one shared 3D / 4D temporal state."""
import torch
from mmdet3d.models import DETECTORS

from .priorocc_4d_lite import PriorOcc4DLite
from ..model_utils.voxel_contrast import height_contrast, reclassify, semantic_overlap, swap_heights
from ..model_utils.prior_supervision import linked_surfaces, static_surface_loss, surface_ce
from ..model_utils.ray_coupling import (boundary_objective, class_surface, conditional_logits,
                                        forecast_source, recover_prior, surface_amplitude)
from ..model_utils.semantic_history import frame_geometry, KinematicTransport, SemanticTransport


@DETECTORS.register_module()
class PriorOcc4DNext(PriorOcc4DLite):
    """The training/loss API is shared. No per-stream state lives in the model."""

    semantic_context = True

    def __init__(self, track_gain=1., damped=False, forecast_hidden=48,
                 use_height_contrast=True, overlap_weight=.075, current_only=False,
                 protect_surface=True, prior_registration=None, passage=None, surface_readout=None,
                 uniform_links=False, ground_lift=None,
                 kinematic_transport=False, full_res_advect=False,
                 maneuver_gamma=0.0, maneuver_deadzone=0.0,
                 vertical_basis=False, ovvr_head=False, ground_res_head=False,
                 priorocc_3b=False, priorocc_v4=False,
                 v4_warm_start=False, v4_gate_warmup_steps=500, **kwargs):
        super().__init__(track_gain=track_gain, damped=damped,
                         forecast_hidden=forecast_hidden,
                         full_res_advect=full_res_advect, **kwargs)
        self.kinematic_transport = kinematic_transport
        self.vertical_basis = vertical_basis
        self.use_ovvr_head = ovvr_head
        self.use_ground_res_head = ground_res_head
        self.use_priorocc_3b = priorocc_3b
        self.use_priorocc_v4 = priorocc_v4
        if (ovvr_head or priorocc_3b) and not vertical_basis:
            raise ValueError('ovvr_head and priorocc_3b require vertical_basis=True')
        if priorocc_3b and ovvr_head:
            raise ValueError('priorocc_3b and ovvr_head are mutually exclusive')
        if priorocc_v4 and (ovvr_head or priorocc_3b or vertical_basis):
            raise ValueError('priorocc_v4 uses layered_k4 and is mutually exclusive with vertical_basis/ovvr/3b')
        if priorocc_v4 and not getattr(self.img_view_transformer, 'layered_k4', False):
            raise ValueError('priorocc_v4 requires img_view_transformer.layered_k4=True')
        if kinematic_transport:
            self.transport = KinematicTransport(
                self.horizons_sec, self.forecaster.cell_size,
                maneuver_gamma=maneuver_gamma, maneuver_deadzone=maneuver_deadzone)
        else:
            self.transport = SemanticTransport(self.horizons_sec, self.forecaster.cell_size)
        self.use_height_contrast = use_height_contrast and self.direct_prior
        self.prior_registration = prior_registration
        self.overlap_weight = overlap_weight
        self.swap_height_evidence = False
        self.current_only = current_only
        self.protect_surface = protect_surface
        self.uniform_links = uniform_links
        self.gradient_audit = None
        self.ray_sign = 1.
        self.prior_recovery = None  # Fixed-weight evaluation intervention only.
        self.ground_policy = None  # Optional decision probe, never used during training.
        channels = self.img_view_transformer.out_channels
        self.passage = passage if self.direct_prior else None
        if surface_readout not in (None, 'root', 'balanced'):
            raise ValueError('Unknown surface readout')
        self.surface_readout = surface_readout
        self.ground_lift = ground_lift
        self.use_ground_rows = ground_lift in ('rows', 'clipped', 'bregman', 'coherent')
        self.row_control = None  # Inference only. Keep the coarse logits unchanged.
        if ground_lift is not None and (
                ground_lift not in ('relative', 'absolute', 'vertical', 'horizontal', 'rows',
                                    'sharp', 'clipped', 'bregman', 'coherent')
                or not self.direct_prior or self.passage != 'signed' or surface_readout != 'balanced'
                or prior_registration is not None
                or not self.img_view_transformer.center_bins):
            raise ValueError('Ground lift requires balanced signed hits and centered rays')
        if self.passage is not None and (channels % 2 or not getattr(
                self.img_view_transformer, 'order_from_prior', False) or
                self.passage not in ('signed', 'front', 'distance')):
            raise ValueError('Passage needs a local assignment and an even number of channels')
        self.ray_order = None
        if not getattr(self.img_view_transformer, 'order_from_prior', False):
            self.ray_order = torch.nn.Conv2d(channels, 17, 1)
            torch.nn.init.zeros_(self.ray_order.weight)
            torch.nn.init.zeros_(self.ray_order.bias)
        self.semantic_bev = torch.nn.Conv2d(17, channels, 1, bias=False)
        torch.nn.init.zeros_(self.semantic_bev.weight)
        self.vertical_bev = None
        self.ovvr_net = None
        self.priorocc_3b_head = None
        self.priorocc_v4_head = None
        self.v4_mode = 'moe'
        self.v4_zflip = False
        self._train_v4_aux = None
        if self.use_priorocc_v4:
            from ..model_utils.priorocc_v4 import PriorOccV4GeoSemMoE
            grid = self.img_view_transformer.grid_config
            self.priorocc_v4_head = PriorOccV4GeoSemMoE(
                base_dim=self.occ_head.in_dim,
                nz=self.occ_head.Dz,
                num_classes=self.occ_head.num_classes,
                z_range=(grid['z'][0], grid['z'][1]),
                warm_start_residual=v4_warm_start,
                gate_warmup_steps=v4_gate_warmup_steps)
            if not v4_warm_start:
                # Standalone single-decoder mode: occ_head is kept only for loss() and ckpt compat.
                for p in self.occ_head.parameters():
                    p.requires_grad = False
        if self.vertical_basis:
            if self.use_priorocc_3b:
                from ..model_utils.priorocc_3b import PriorOcc3BDecoder
                grid = self.img_view_transformer.grid_config
                self.priorocc_3b_head = PriorOcc3BDecoder(
                    base_dim=self.occ_head.in_dim, c=24,
                    nz=self.occ_head.Dz, num_classes=self.occ_head.num_classes,
                    z_range=(grid['z'][0], grid['z'][1]), vert_w=64,
                    use_ground=False)
            elif self.use_ovvr_head:
                from ..model_utils.visibility_height import FactorizedRayHead2D
                grid = self.img_view_transformer.grid_config
                self.ovvr_net = FactorizedRayHead2D(
                    grid['x'], grid['y'], (grid['z'][0], grid['z'][1]),
                    nz=self.occ_head.Dz, vert_w=64,
                    base_dim=self.occ_head.in_dim,
                    num_classes=self.occ_head.num_classes)
            else:
                self.vertical_bev = torch.nn.Conv2d(64, channels, 1, bias=False)
                torch.nn.init.zeros_(self.vertical_bev.weight)
        self.ground_res_head = None
        self._train_ground_delta = None
        if self.use_ground_res_head:
            if self.ground_lift is None:
                raise ValueError('ground_res_head requires ground_lift')
            from ..model_utils.visibility_height import DecoupledGroundResidual2D
            self.ground_res_head = DecoupledGroundResidual2D()
        # Zero start preserves the pretrained classifier. Keep the same
        # parameter layout for inference-time counterfactuals.
        self.xyz_gain = torch.nn.Parameter(torch.zeros(17), requires_grad=self.use_height_contrast)
        if self.horizons_sec != [0.5, 1., 1.5, 2.]:
            raise ValueError('Next requires four 2 Hz targets')

    def _project(self, image, geometry, key=False):
        # All quantities here are local to one observation. Do not cache
        # anything after ego alignment or temporal fusion.
        x, _ = self.image_encoder(image.contiguous())
        if self.use_ground_rows:
            flat, seg, raw, rows = self.semantic_injector(x.flatten(0, 1), return_raw=True,
                                                          return_rows=True)
        else:
            flat, seg, raw = self.semantic_injector(x.flatten(0, 1), return_raw=True)
        vt = self.img_view_transformer
        view = [flat.reshape_as(x), *geometry, vt.get_mlp_input(*geometry)]
        evidence = association = passage = None
        if self.direct_prior:
            opts = {} if self.prior_registration is None else dict(prior_registration=self.prior_registration)
            if key and self.passage is not None:
                opts['passage'] = self.passage
            projection = vt(
                view, sem_logits=seg, pool_semantics=True, ray_order=self.ray_order,
                ray_sign=self.ray_sign, return_geometry=key and self.use_height_contrast, **opts)
            lifted, depth, points, association = projection[:4]
            vertical = None
            if key and self.passage is not None:
                # Keep passage and vertical basis out of the stream cache and class matches.
                if self.use_priorocc_v4:
                    lifted, passage, vertical = lifted.split((vt.out_channels + 17, 17, 156), 1)
                elif self.vertical_basis:
                    lifted, passage, vertical = lifted.split((vt.out_channels + 17, 17, 64), 1)
                else:
                    lifted, passage = lifted.split((vt.out_channels + 17, 17), 1)
            if key and self.prior_registration is not None:
                # Height votes and the measured conditional image loss must
                # use the very same distribution as both BEVPool terms.
                raw = projection[4].clamp_min(1e-12).log()
            if key and self.use_height_contrast:
                prior = seg.softmax(1) if self.prior_registration is None else projection[4]
                evidence = height_contrast(points, depth, prior,
                                           lifted[:, vt.out_channels:], vt.grid_config,
                                           self.occ_head.Dz, association)
        else:
            lifted, depth, _ = vt(view, sem_logits=seg)
        if self.ground_lift is not None:
            # A window may reuse only camera-local inputs. Re-query the new key
            # plane even when a previous frame is an exact cache hit.
            pair = seg.float().softmax(1)[:, 11:14:2].contiguous()
            lifted = (lifted, pair, depth)
            if self.use_ground_rows:
                lifted += (rows,)
        raw_out = (raw, association, passage, vertical) if (key and (self.vertical_basis or self.use_priorocc_v4)) else (raw, association, passage)
        return lifted, depth, raw_out, evidence

    def _semantic_residual(self, prior, passage, previous=None):
        if self.prior_recovery is not None:
            if self.training or self.prior_recovery not in ('scene', 'local', 'source') or previous is None:
                raise ValueError('Recovery needs an evaluation model and aligned history')
            if self.prior_recovery == 'source' and self.surface_readout != 'balanced':
                raise ValueError('Separate class gains require balanced surface readout')
            prior = recover_prior(prior, previous, local=self.prior_recovery != 'scene',
                                  source_gain=self.prior_recovery == 'source')
        if self.surface_readout == 'root':
            prior = surface_amplitude(prior)
        elif self.surface_readout == 'balanced' and self.prior_recovery != 'source':
            prior = class_surface(prior)
        if passage is None:
            return self.semantic_bev(prior)
        # The same C x 17 weights read two complementary views. With zero
        # passage this is identical to the original ungrouped projection.
        pair = torch.cat((prior + passage, prior - passage), 1)
        return torch.nn.functional.conv2d(pair, self.semantic_bev.weight, groups=2)

    def _encode(self, inputs, image_window=None):
        images, geometry, frame_to_key, poses = frame_geometry(inputs)
        bda = inputs[6]
        features, priors, observations = [], [], []
        channels = self.img_view_transformer.out_channels
        for i, image in enumerate(images):
            if image_window is None:
                lifted, depth, raw, evidence = self._project(image, geometry[i], key=i == 0)
            else:
                lifted, depth, raw, evidence = image_window.lift(
                    self, image, geometry[i], i, self._project)
            if self.ground_lift is not None:
                lifted, *camera = lifted
                if self.row_control is not None:
                    if self.training or not self.use_ground_rows or self.row_control not in ('flat', 'flip', 'sharp'):
                        raise ValueError('Row controls require the four-row model in eval mode')
                    if self.row_control != 'sharp':
                        camera[2] = camera[2].flip(1) if self.row_control == 'flip' else camera[2]*0.
                observations.append(camera)
            if i == 0:
                if self.vertical_basis or self.use_priorocc_v4:
                    key_seg, assignment, passage, key_vertical = raw
                else:
                    key_seg, assignment, passage = raw
                    key_vertical = None
                key_depth, key_evidence = depth, evidence
            else:
                lifted = self.shift_feature(lifted, [frame_to_key[:, 0], frame_to_key[:, i]], bda)
            features.append(lifted[:, :channels])
            if self.direct_prior:
                mass = lifted[:, channels:]
                priors.append(mass / mass.sum(1, keepdim=True).clamp_min(1.))

        matches = temporal = None
        if self.forecaster.track_gain:
            matches = self.transport(features, priors)
            features, temporal = self.transport.fuse(features, priors, matches)
        # The current 3D encoder sees the joint distribution even if the
        # trajectory module has no match. Empty columns have no residual.
        ground_map = None
        if self.direct_prior:
            # Never feed transferred identities back into matching or the stream cache.
            previous = priors[1] if self.prior_recovery is not None and len(priors) > 1 else None
            current = priors[0]
            if observations:
                from ..model_utils.ground_lift import ground_maps
                if self.prior_recovery is not None:
                    raise ValueError('Do not combine ground lift and post-lift prior recovery')
                current = current.clone()
                with torch.autocast(device_type=current.device.type, enabled=False):
                    ground = ground_maps(observations, geometry, frame_to_key, images[0].shape[-2:],
                                         self.img_view_transformer.grid_config, current.shape[-2:],
                                         'sharp' if self.row_control == 'sharp' else self.ground_lift)
                ground_map = ground
                current[:, 11:14:2] = ground.to(current)
            features[0] = features[0] + self._semantic_residual(current, passage, previous)
            if self.vertical_bev is not None and key_vertical is not None:
                features[0] = features[0] + self.vertical_bev(key_vertical.to(features[0]))
        levels = self.img_bev_encoder_backbone(torch.cat(features, dim=1))
        bev, context = self.img_bev_encoder_neck(levels, return_context=True)
        if not self.direct_prior:
            empty = bev.new_zeros(bev.size(0), key_seg.size(1), *bev.shape[-2:])
            priors = [empty, empty]
        motion = (priors, poses[:, 2], poses[:, 0], bda, matches, (context, temporal),
                  key_evidence, assignment)
        need_v = (self.ovvr_net is not None or self.priorocc_3b_head is not None or self.priorocc_v4_head is not None) and key_vertical is not None
        need_g = (self.ground_res_head is not None or self.priorocc_3b_head is not None) and ground_map is not None
        if (self.use_ground_rows and self.training) or need_v or need_g:
            motion += (observations[0][2] if (self.use_ground_rows and self.training) else None,)
        if need_v or need_g:
            motion += (key_vertical if need_v else None,)
        if need_g:
            motion += (ground_map,)
        return bev, key_depth, key_seg, motion

    def _decode(self, bev, motion, audit=None):
        evidence = motion[6]
        if self.priorocc_v4_head is not None and len(motion) > 9 and motion[9] is not None:
            base_logits = self.occ_head(bev) if self.priorocc_v4_head.warm_start_residual else None
            if self.training:
                logits, v4_aux = self.priorocc_v4_head(
                    motion[9].to(bev), bev, base_logits=base_logits,
                    mode=self.v4_mode, z_flip=self.v4_zflip, return_aux=True)
                self._train_v4_aux = v4_aux
            else:
                logits = self.priorocc_v4_head(
                    motion[9].to(bev), bev, base_logits=base_logits,
                    mode=self.v4_mode, z_flip=self.v4_zflip, return_aux=False)
        else:
            logits = self.occ_head(bev)
            if self.priorocc_3b_head is not None and len(motion) > 9 and motion[9] is not None:
                delta = self.priorocc_3b_head(motion[9].to(bev), bev, None)
                delta = delta.view(logits.size(0), self.occ_head.Dz, self.occ_head.num_classes,
                                   logits.size(2), logits.size(1)).permute(0, 4, 3, 1, 2)
                logits = logits + delta.to(logits.dtype)
            elif self.ovvr_net is not None and len(motion) > 9 and motion[9] is not None:
                delta = self.ovvr_net(motion[9].to(bev), bev)
                delta = delta.view(logits.size(0), self.occ_head.Dz, self.occ_head.num_classes,
                                   logits.size(2), logits.size(1)).permute(0, 4, 3, 1, 2)
                logits = logits + delta.to(logits.dtype)
        if audit is not None:
            if self.training or self.swap_height_evidence or evidence is None:
                raise ValueError('Run the voxel audit only on intact Next inference')
            original = logits.argmax(-1).to(torch.uint8)
            swapped = reclassify(logits, swap_heights(evidence, self.occ_head.Dz),
                                 self.xyz_gain, labels_only=original)
            audit.extend((original, swapped))
        if self.swap_height_evidence:
            if self.training or evidence is None:
                raise ValueError('Height swaps require intact Next inference')
            evidence = swap_heights(evidence, self.occ_head.Dz)
        logits = reclassify(logits, evidence, self.xyz_gain)
        if self.ground_res_head is not None and len(motion) > 10 and motion[10] is not None:
            g_delta = self.ground_res_head(motion[10].to(logits)).permute(0, 3, 2, 1)
            if self.training:
                # Stateless handoff to _current_losses for detached ground-margin BCE
                self._train_ground_delta = (g_delta, logits.detach())
            else:
                from ..model_utils.visibility_height import apply_class_isolated_ground_delta
                logits = apply_class_isolated_ground_delta(logits, g_delta)
        return logits

    def _current_losses(self, logits, labels, mask):
        losses = super()._current_losses(logits, labels, mask)
        if self.overlap_weight:
            losses['loss_semantic_overlap'] = self.overlap_weight * semantic_overlap(
                logits, labels, mask)
        pending = self._train_ground_delta
        self._train_ground_delta = None
        if pending is not None:
            g_delta, base_logits = pending
            g_mask = ((labels == 11) | (labels == 13)) & mask.bool()
            if g_mask.any():
                y_g = (labels[g_mask] == 13).float()
                margin = (base_logits[..., 13] - base_logits[..., 11]).float() + g_delta.float()
                loss_g = torch.nn.functional.binary_cross_entropy_with_logits(margin[g_mask], y_g)
            else:
                loss_g = g_delta.float().sum() * 0.
            losses['loss_ground_breg'] = loss_g
        pending_v4 = self._train_v4_aux
        self._train_v4_aux = None
        if pending_v4 is not None and self.priorocc_v4_head is not None:
            losses.update(self.priorocc_v4_head.compute_aux_losses(pending_v4, labels, mask))
        return losses

    def _surface_training(self, seg, motion, logits, batch, losses):
        pairs = batch['gt_surface_pairs']
        surface, index = batch['gt_surface'], batch['gt_surface_index']
        near_depth, far_depth, far_label, far_index = pairs.unbind(-1)
        near = conditional_logits(seg, motion[7], near_depth)
        far = conditional_logits(seg, motion[7], far_depth)
        seg_cfg = self.semantic_injector.loss_2d_seg or {}
        if self.use_ground_rows:
            from ..model_utils.ground_rows import subrow_loss
            labels_2d = batch['gt_semantic_2d_history'][:, 0].flatten(0, 1)
            losses['loss_prior_rows'] = seg_cfg.get('loss_weight', 1.) * subrow_loss(motion[8], labels_2d)
        linked = joint = None
        covered = surface != 255
        if 'gt_pixel_links' in batch:
            linked, joint = linked_surfaces(seg, motion[7], logits, batch['voxel_semantics'],
                                            batch['mask_camera'], batch['gt_pixel_links'], self.uniform_links)
            covered = covered | linked[1].reshape_as(covered)
        losses['loss_2d_seg'] = seg_cfg.get('loss_weight', 1.) * surface_ce(
            near, surface, batch['gt_semantic_2d_history'][:, 0], second=(far, far_label),
            linked=linked)
        losses['surface_coverage'] = covered.float().mean()
        b = logits.shape[0]
        # Concatenate endpoints within each batch item, never across scenes.
        images = torch.cat((near.reshape(b, -1, *near.shape[1:]),
                            far.reshape(b, -1, *far.shape[1:])), 1).flatten(0, 1)
        labels = torch.cat((surface, far_label), 1)
        indices = torch.cat((index, far_index), 1)
        if joint is None:
            joint = static_surface_loss(images, logits, labels, indices, tuple(range(17)))
        losses['loss_prior_surface'] = self.static_weight * joint
        boundary, diagnostics = boundary_objective(
            near, far, logits, surface, index, pairs, batch['gt_free_index'])
        losses['loss_boundary'] = self.static_weight * boundary
        losses.update(diagnostics)
        if self.current_only or not self.protect_surface:
            return logits
        source, count = forecast_source(
            logits, images, labels, indices, batch['voxel_semantics'],
            batch['mask_camera'], self.gradient_audit)
        losses['protected_sites'] = logits.new_tensor(float(count))
        return source
