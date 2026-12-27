"""Replace only the explicit anti-swap term in the six-epoch reflect recipe.

Both variants have the same per-example forward loss. Only projected_pair
accounts for the local normalization when differentiating the offsets.
Inference uses unmodified camera, lift, spatial and temporal modules.
"""
import math

import torch

from tools.eval import assignment_v176 as assignment, protocol_v150 as views

ARMS = dict(projected_pair=views.ARMS['reflect'], uncentered_pair=views.ARMS['reflect'])
PROTOCOL = 'fixed_local_pair_marginals'
b = views.train.b
SOURCES = (assignment, views, *views.SOURCES, b.surface, b.pv7, b.pv6)


def check_model(model):
    if (model.spatial.variant != views.train.BASE_MODEL or not model.use_history
            or model.temporal_objective != 'independent' or model.spatial.requires_prior
            or getattr(model.spatial, 'live_transform', None) is not None):
        raise ValueError('Expected the ordinary camera student, unchanged lift and history')


class Student(views.Student):
    def configure(self, arm, seed):
        if arm not in ARMS:
            raise ValueError('Unknown pair objective')
        check_model(self)
        self.pair_arm = arm
        self.pair_stats = None
        super().configure('reflect', seed)

    def _losses(self, inputs, t, y, dp, aux, previous):
        check_model(self)
        losses = super()._losses(inputs, t, y, dp, aux, previous)
        # Preserve the core exactly. It constructs its pairs locally. Recompute
        # the identical coordinates here, without changing any shared function.
        pairs = b.surface.surface_pairs(inputs.current.points, t.gt[:, 0], t.mask[:, 0], b.GRID_CFG)
        value, stats = assignment.loss(aux['joint'], pairs, b.D_BINS, b.FH*b.FW,
                                      projected=self.pair_arm == 'projected_pair')
        stats['v176_original'] = losses['loss_pair'].detach()
        losses['loss_pair'] = .2*value
        self.pair_stats = (len(pairs)/len(y), stats)
        return losses

    def train_step(self, data, optimizer=None, **kwargs):
        if getattr(self, 'pair_arm', None) not in ARMS or self.pair_stats is not None:
            raise ValueError('Configure a fresh training step')
        try:
            result = super().train_step(data, optimizer, **kwargs)
            count, stats = self.pair_stats
            values = torch.stack(list(stats.values())).detach().cpu().tolist()
            result['log_vars'].update(dict(zip(stats, values)), v176_pairs=count,
                                      v176_projected=float(self.pair_arm == 'projected_pair'))
            return result
        finally:
            self.pair_stats = None


def restore(model, meta):
    """Validate the training marker, leaving the exported inference graph intact."""
    check_model(model)
    arm = meta.get('mode')
    curve = meta.get('training') or ()
    details = meta.get('details') or {}
    if (arm not in ARMS or len(curve) != ARMS[arm] or meta.get('epochs') != len(curve)
            or details.get('experiment') != 'v176' or details.get('protocol') != PROTOCOL
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective') != 'independent' or model.projector is not None
            or meta.get('model') != views.train.BASE_MODEL):
        raise ValueError('Mismatched pair objective metadata')
    for i, r in enumerate(curve, 1):
        if (r.get('epoch') != i or r.get('v176_projected') != (arm == 'projected_pair')
                or not all(math.isfinite(r.get(k, 0.)) and r.get(k, 0.) > 0.
                           for k in ('loss_pair', 'v176_original', 'v176_pairs'))
                or not all(0. <= r.get(k, -1.) <= 1. for k in ('v176_win', 'v176_shift', 'v176_positive'))):
            raise ValueError('Invalid pairing marker or measurements')
