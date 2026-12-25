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
                 vertical_basis=False, ovvr_head=False, **kwargs):
        super().__init__(track_gain=track_gain, damped=damped,
                         forecast_hidden=forecast_hidden,
                         full_res_advect=full_res_advect, **kwargs)
        self.kinematic_transport = kinematic_transport
        self.vertical_basis = vertical_basis
        self.use_ovvr_head = ovvr_head
        if ovvr_head and not vertical_basis:
            raise ValueError('ovvr_head requires vertical_basis=True')
        transport_cls = KinematicTransport if kinematic_transport else SemanticTransport
        self.transport = transport_cls(self.horizons_sec, self.forecaster.cell_size)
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
        if self.vertical_basis:
            if self.use_ovvr_head:
                # Bias-free, zero-init orthogonal residual: zero 47-ch input => exact 0.000 delta.
                self.ovvr_net = torch.nn.Sequential(
                    torch.nn.Conv2d(47, 48, 3, padding=1, bias=False),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Conv2d(48, 64, 1, bias=False),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Conv2d(64, self.occ_head.Dz * 18, 1, bias=False))
                torch.nn.init.zeros_(self.ovvr_net[-1].weight)
            else:
                self.vertical_bev = torch.nn.Conv2d(47, channels, 1, bias=False)
                torch.nn.init.zeros_(self.vertical_bev.weight)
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
                if self.vertical_basis:
                    lifted, passage, vertical = lifted.split((vt.out_channels + 17, 17, 47), 1)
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
        raw_out = (raw, association, passage, vertical) if (key and self.vertical_basis) else (raw, association, passage)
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
                if self.vertical_basis:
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
        if self.use_ground_rows and self.training:
            motion += (observations[0][2],)
        if self.ovvr_net is not None and key_vertical is not None:
            if len(motion) == 8:
                motion += (None,)
            motion += (key_vertical,)
        return bev, key_depth, key_seg, motion

    def _decode(self, bev, motion, audit=None):
        evidence = motion[6]
        logits = self.occ_head(bev)
        if self.ovvr_net is not None and len(motion) > 9 and motion[9] is not None:
            delta = self.ovvr_net(motion[9].to(logits))
            delta = delta.view(logits.size(0), self.occ_head.Dz, 18,
                               logits.size(2), logits.size(1)).permute(0, 4, 3, 1, 2)
            logits = logits + delta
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
        return reclassify(logits, evidence, self.xyz_gain)

    def _current_losses(self, logits, labels, mask):
        losses = super()._current_losses(logits, labels, mask)
        if self.overlap_weight:
            losses['loss_semantic_overlap'] = self.overlap_weight * semantic_overlap(
                logits, labels, mask)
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
