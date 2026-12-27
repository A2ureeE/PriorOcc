"""Optional raw v173/v175 training recipe. Preserves v150 reflection and every inference module."""
from tools.eval import depth_event_v209 as event, protocol_v150 as views

ARMS = {'event_'+key: views.ARMS['reflect'] for key in event.MODES}
SOURCES = (event, views, *views.SOURCES, event.windows, views.train.b.surface)
PROTOCOL = 'quadrant_depth_event'


class Student(views.Student):
    def configure(self, arm, seed):
        if (arm not in ARMS or self.spatial.variant != views.train.BASE_MODEL or
                not self.use_history or self.spatial.requires_prior):
            raise ValueError('Expected the ordinary training student')
        self.event_mode = arm.removeprefix('event_')
        super().configure('reflect', seed)

    def train_step(self, data, optimizer=None, **kwargs):
        if getattr(self, 'event_mode', None) not in event.MODES:
            raise ValueError('Configure the training-only event')
        old = self.projector
        self.projector = event.Projector(old)
        try:
            return super().train_step(data, optimizer, **kwargs)
        finally:
            self.projector = old

    def _losses(self, inputs, t, y, dp, aux, previous):
        nearest, sensor = event.unpack(t.lidar_depth)
        losses = super()._losses(inputs, t._replace(lidar_depth=nearest), y, dp, aux, previous)
        b = views.train.b
        hits = b.surface.quadrant_hits(inputs.current.points, t.gt[:, 0], t.mask[:, 0], b.GRID_CFG)
        delta = event.event_delta(dp, hits, sensor, self.event_mode)
        losses['loss_depth'] = losses['loss_depth'] + .5*delta
        return losses
