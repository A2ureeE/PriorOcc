"""Matched six-camera students with an extra class-preserving sparse height path."""
from tools.eval import vertical_v180 as vertical, protocol_v150 as views

ARMS = dict.fromkeys(vertical.MODES,6)
PROTOCOL = 'class_conditioned_vertical_readout'
SOURCES = (vertical,views,*views.SOURCES,views.train.b.pv7)


class Student(views.Student):
    def _install(self):
        # Warm starts load head and spatial separately. Register after both, before AdamW.
        if not hasattr(self.head,'vertical'):
            self.head.vertical = vertical.HeightReadout().to(self.weights.device)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if not strict or 'head.vertical.kernel' not in state_dict:
            raise ValueError('A whole student must include its learned height filters')
        self._install()
        return super().load_state_dict(state_dict,strict=True,assign=assign)

    def configure(self,arm,seed):
        if (arm not in ARMS or not self.spatial.net.factorized or not self.use_history or
                self.spatial.variant!=views.train.BASE_MODEL or
                views.train.b.GRID_CFG!=dict(x=(-40.,40.,.4),y=(-40.,40.,.4),z=(-1.,5.4,.4))):
            raise ValueError('Expected an unmodified matched camera student')
        self._install()
        super().configure('reflect',seed)
        self.height_mode = arm

    def _frame(self,frame,train):
        if hasattr(self.spatial,'live_transform'):
            raise ValueError('An independent lift is required')
        sites = vertical.Sites()
        self.spatial.live_transform = sites
        try:
            y,dp,aux,state = super()._frame(frame,train)
            y = self.head.vertical(y,sites,self.height_mode)
            return y,dp,aux,state
        finally:
            del self.spatial.live_transform

    def train_step(self,data,optimizer=None,**kwargs):
        result = super().train_step(data,optimizer,**kwargs)
        result['log_vars']['readout_'+self.height_mode] = 1.
        return result


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training') or ()
    if (arm not in ARMS or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or (meta.get('details') or {}).get('experiment')!='v180'
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta.get('model')!=views.train.BASE_MODEL
            or not hasattr(model.head,'vertical')
            or any(r.get('epoch')!=i or r.get('readout_'+arm)!=1.
                   or sum(k.startswith('readout_') for k in r)!=1
                   for i,r in enumerate(rows,1))):
        raise ValueError('Unmatched height experiment')
    model.configure(arm,meta['seed'])
