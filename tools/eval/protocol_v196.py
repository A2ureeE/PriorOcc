"""Fixed-budget raster controls. Always use the paired camera-data runner."""
from tools.eval import camera_v196 as c, protocol_v150 as views

# The original RGB stretch is the registered v150/reflect student. The first
# three alternatives complete a two-by-two appearance and field-of-view trial.
ARMS = dict.fromkeys(('swapped','bottom_rgb','bottom_bgr','center_bgr','cubic_bgr'),6)
PROTOCOL = 'registered_camera_raster'
SOURCES = (c,views,*views.SOURCES,views.train.b.pv7,views.train.b.pv6,views.train.b.surface)


class Student(views.Student):
    def configure(self,arm,seed):
        if (arm not in ARMS or self.spatial.variant!=views.train.BASE_MODEL or not self.use_history
                or self.projector is not None and (not isinstance(self.projector,c.Windows)
                                                   or self.projector.policy!=arm)):
            raise ValueError('Use only matching registered images and depth with train_v196')
        super().configure('reflect',seed)
        self.arm = arm


def identity(arm,signature):
    grid,swap = c.POLICIES[arm]
    return dict(grid=grid,channels='BGR' if swap else 'RGB',grid_spec=list(c.GRIDS[grid]),
                alternate_inputs=signature)


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training',())
    details = meta.get('details') or {}
    if (arm not in ARMS or meta.get('model')!=views.train.BASE_MODEL
            or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or not meta.get('use_history') or meta.get('temporal_objective')!='independent'
            or meta.get('teacher') is not None or model.projector is not None
            or details.get('experiment')!='v196' or details.get('protocol')!=PROTOCOL
            or any(details.get(k)!=v for k,v in identity(arm,c.ar.digest(c.CACHE/'inputs.json')).items())):
        raise ValueError('Unexpected raster trial')
    model.configure(arm,meta['seed'])
