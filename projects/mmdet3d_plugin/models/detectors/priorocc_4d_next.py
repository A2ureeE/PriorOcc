"""Frame-local semantic projection and one shared 3D / 4D temporal state."""
import torch
from mmdet3d.models import DETECTORS

from .priorocc_4d_lite import PriorOcc4DLite
from ..model_utils.voxel_contrast import height_contrast, reclassify, semantic_overlap, swap_heights
from ..model_utils.semantic_history import frame_geometry, SemanticTransport


@DETECTORS.register_module()
class PriorOcc4DNext(PriorOcc4DLite):
    """The training/loss API is shared. No per-stream state lives in the model."""

    semantic_context = True

    def __init__(self, track_gain=1., damped=False, forecast_hidden=48,
                 use_height_contrast=True, overlap_weight=.075, **kwargs):
        super().__init__(track_gain=track_gain, damped=damped,
                         forecast_hidden=forecast_hidden, **kwargs)
        self.transport = SemanticTransport(self.horizons_sec, self.forecaster.cell_size)
        self.use_height_contrast = use_height_contrast and self.direct_prior
        self.overlap_weight = overlap_weight
        self.swap_height_evidence = False
        # Zero start preserves the pretrained classifier. Keep the same
        # parameter layout for inference-time counterfactuals.
        self.xyz_gain = torch.nn.Parameter(torch.zeros(17))
        if self.horizons_sec != [0.5, 1., 1.5, 2.]:
            raise ValueError('Next requires four 2 Hz targets')

    def _project(self, image, geometry, key=False):
        # All quantities here are local to one observation. Do not cache
        # anything after ego alignment or temporal fusion.
        x, _ = self.image_encoder(image.contiguous())
        flat, seg, raw = self.semantic_injector(x.flatten(0, 1), return_raw=True)
        vt = self.img_view_transformer
        view = [flat.reshape_as(x), *geometry, vt.get_mlp_input(*geometry)]
        if key and self.use_height_contrast:
            lifted, depth, _, points = vt(view, sem_logits=seg, pool_semantics=True,
                                          return_geometry=True)
            mass = lifted[:, vt.out_channels:]
            evidence = height_contrast(points, depth, seg.softmax(1), mass,
                                       vt.grid_config, self.occ_head.Dz)
        else:
            lifted, depth, _ = vt(view, sem_logits=seg, pool_semantics=self.direct_prior)
            evidence = None
        return lifted, depth, raw, evidence

    def _encode(self, inputs, image_window=None):
        images, geometry, frame_to_key, poses = frame_geometry(inputs)
        bda = inputs[6]
        features, priors = [], []
        channels = self.img_view_transformer.out_channels
        for i, image in enumerate(images):
            if image_window is None:
                lifted, depth, raw, evidence = self._project(image, geometry[i], key=i == 0)
            else:
                lifted, depth, raw, evidence = image_window.lift(
                    self, image, geometry[i], i, self._project)
            if i == 0:
                key_depth, key_seg, key_evidence = depth, raw, evidence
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
        levels = self.img_bev_encoder_backbone(torch.cat(features, dim=1))
        bev, context = self.img_bev_encoder_neck(levels, return_context=True)
        if not self.direct_prior:
            empty = bev.new_zeros(bev.size(0), key_seg.size(1), *bev.shape[-2:])
            priors = [empty, empty]
        motion = (priors, poses[:, 2], poses[:, 0], bda, matches, (context, temporal), key_evidence)
        return bev, key_depth, key_seg, motion

    def _decode(self, bev, motion, audit=None):
        evidence = motion[6]
        logits = self.occ_head(bev)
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
