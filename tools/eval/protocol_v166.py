"""Cross the lift's per-depth class assignment with explicit surface-pair supervision.

The fourth cell, v150/reflect, already exists. All cells have the same six
epochs of mirrored RGB updates. The joint support loss remains active even
without the explicit two-surface order term. Evaluation must restore the
lift rule from the checkpoint's JSON, including on cached history.
"""
import torch

from tools.eval import audit_live_pairing as audit
from tools.eval import protocol_v150 as views

# (replace accepted per-depth probabilities by ray mean, keep pair loss)
DESIGN = {'raymean': (True, True), 'nopair': (False, False),
          'mean_nopair': (True, False)}
ARMS = {name: views.ARMS['reflect'] for name in DESIGN}
SOURCES = (views, *views.SOURCES, audit, views.train.b.surface, views.train.b.pv7)


def ray_mean(q, mass, pixel, count, column, n_column):
    """Use the original live support and preserve per-pixel, per-class mass.

    pixel is the full ID, including batch and camera. Only the resulting
    conditional changes. Both the normalized sum and the depth masses remain
    differentiable. Keep the reductions out of reduced precision.
    """
    if (q.ndim != 2 or q.shape[1] != 17 or mass.shape != (len(q),)
            or pixel.shape != mass.shape or pixel.dtype != torch.long
            or not q.is_floating_point() or not mass.is_floating_point()):
        raise ValueError('Expected aligned 17-class probabilities, depth masses and global pixels')
    dtype = torch.promote_types(torch.promote_types(q.dtype, mass.dtype), torch.float32)
    return audit.marginal(q.to(dtype), mass.to(dtype), pixel, count)


def install(model, arm):
    if arm not in DESIGN:
        raise ValueError('Unknown assignment experiment')
    if (model.spatial.variant != views.train.BASE_MODEL or not model.use_history
            or model.temporal_objective != 'independent'
            or getattr(model.spatial, 'live_transform', None) is not None):
        raise ValueError('A clean joint history student is required')
    if DESIGN[arm][0]:
        model.spatial.live_transform = ray_mean


def restore_inference(model, meta):
    """Reinstall the exact training lift after strict loading of ordinary tensors.

    The flags in the training curve make relabelling one arm as another
    detectable, even when their parameter schemas match.
    """
    arm = meta.get('mode')
    rows = meta.get('training') or ()
    if ((meta.get('details') or {}).get('experiment') != 'v166'
            or meta.get('model') != views.train.BASE_MODEL or arm not in ARMS
            or meta.get('epochs') != ARMS[arm] or len(rows) != ARMS[arm]
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective') != 'independent'
            or model.projector is not None):
        raise ValueError('Missing or inconsistent v166 checkpoint metadata')
    mean, paired = DESIGN[arm]
    if any(r.get('epoch') != i or r.get('v166_mean') != mean
           or ('loss_pair' in r) != paired for i, r in enumerate(rows, 1)):
        raise ValueError('Training records and assignment arm disagree')
    install(model, arm)


class Student(views.Student):
    def configure(self, arm, seed):
        install(self, arm)
        self.average, self.paired = DESIGN[arm]
        super().configure('reflect', seed)

    def _losses(self, *args, **kwargs):
        losses = super()._losses(*args, **kwargs)
        if not self.paired:
            # Remove only the discriminative quadrant-pair term. Keep all
            # targets for joint support, visible surfaces and geometry.
            losses.pop('loss_pair')
        return losses

    def train_step(self, data, optimizer=None, **kwargs):
        if getattr(self.spatial, 'live_transform', None) is not (ray_mean if self.average else None):
            raise ValueError('Training lift was changed after configuration')
        result = super().train_step(data, optimizer, **kwargs)
        result['log_vars']['v166_mean'] = float(self.average)
        return result
