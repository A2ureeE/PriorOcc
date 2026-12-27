"""Independent repeats of v150 reflect, with no change to the data or model."""
from tools.eval import protocol_v150 as views

ARMS = dict(repeat_a=6,repeat_b=6)
PROTOCOL = 'unchanged_reflect_repeats'
SOURCES = (views,*views.SOURCES,views.train.b.pv7,views.train.b.pv6,views.train.b.surface)


class Student(views.Student):
    def configure(self,arm,seed):
        if arm not in ARMS or self.spatial.variant!=views.train.BASE_MODEL or not self.use_history:
            raise ValueError('Expected a reflect replication')
        super().configure('reflect',seed)


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training',())
    if (arm not in ARMS or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or meta.get('model')!=views.train.BASE_MODEL or meta.get('teacher') is not None
            or not meta.get('use_history') or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta['details']['experiment']!='v193'
            or meta['details']['protocol']!=PROTOCOL):
        raise ValueError('Unexpected replication identity')
    model.configure(arm,meta['seed'])
