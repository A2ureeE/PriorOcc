"""Select exactly three camera replays after a complete joint occupancy backward pass."""
from tools.eval import protocol_v150 as views, replay_v204 as budget

ARMS = {'sample_'+k:6 for k in budget.MODES}
PROTOCOL = 'coupled_camera_vjp'
b = views.train.b
SOURCES = (budget,views,*views.SOURCES,b.pv6,b.pv7,b.surface)


class Student(views.Student):
    def configure(self,arm,seed):
        if (arm not in ARMS or self.spatial.variant!=views.train.BASE_MODEL
                or self.spatial.requires_prior or not self.use_history or not self.checkpointing
                or self.temporal_objective!='independent' or hasattr(self.spatial,'subcell')
                or self.encoder.training or any(not p.requires_grad for p in self.encoder.parameters())):
            raise ValueError('Require the base fixed-statistics image encoder and full-view temporal model')
        super().configure('reflect',seed)
        self.arm = arm
        self.draw = None

    def train_step(self,data,optimizer=None,**kwargs):
        if self.draw is not None or self.encoder.training or not self.training:
            raise ValueError('Expected independent six-view encoder statistics')
        self.draw = budget.tickets(data['token'],self.seed,self.visits,self.weights.device)
        try:
            result = super().train_step(data,optimizer,**kwargs)
            result['log_vars'][self.arm] = 1.
            return result
        finally:
            self.draw = None

    def _frame(self,frame,train):
        if not train:
            return super()._frame(frame,train)
        if self.draw is None or self.active_mask is None or not self.training:
            raise ValueError('Use train_step during sampled training')
        images = views.reflect(frame.rgb,self.active_mask)
        features = budget.replay(self.encoder,self.arm[7:],self.draw,images)
        return self.spatial.forward_frame(views.reflect(features,self.active_mask),None,frame.points,
                                          batch_size=len(images)//6,return_aux=True)


def restore(model,meta):
    rows = meta.get('training') or ()
    arm = meta.get('mode')
    details = meta.get('details') or {}
    if (arm not in ARMS or details.get('experiment')!='v204' or details.get('protocol')!=PROTOCOL
            or meta.get('model')!=views.train.BASE_MODEL or meta.get('epochs')!=len(rows)
            or len(rows)!=ARMS[arm] or model.projector is not None or meta.get('teacher') is not None
            or not meta.get('use_history') or meta.get('temporal_objective')!='independent'
            or any(row.get('epoch')!=i or row.get(arm)!=1. or sum(k in ARMS for k in row)!=1
                   for i,row in enumerate(rows,1))):
        raise ValueError('Unmatched sampled replay metadata')
    model.configure(arm,meta['seed'])
