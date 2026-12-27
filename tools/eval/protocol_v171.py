"""Paired one-step RGB windows, with the previous spatial posterior inside lifting."""
import torch
from tools.eval import semantic_history_v171 as memory, protocol_v150 as views

ARMS = dict(direct=6,pooled=6,trade=6,ego_local=6)
SOURCES = (memory,views,*views.SOURCES,views.train.b.pv7)
PROTOCOL = 'single_previous_unmodified'


class Student(views.Student):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Unexpected causal arm')
        self.set_history(arm)
        super().configure('reflect',seed)

    def set_history(self,arm):
        if (arm not in memory.MODES or not self.use_history
                or self.spatial.variant!=views.train.BASE_MODEL
                or getattr(self.spatial,'live_transform',None) is not None):
            raise ValueError('Expected an unmodified RGB lift and the fixed temporal head')
        self.rule = arm
        self.pending = None

    def forward(self,return_loss=True,rescale=False,**batch):
        if getattr(self,'rule',None) not in memory.MODES or self.pending is not None:
            raise ValueError('Initialize one history protocol before starting a window')
        rows = tuple(batch['image_valid'][:,0].nonzero().flatten().tolist())
        self.pending = (rows,batch['prev2cur'][:,1]) if rows else None
        try:
            result = super().forward(return_loss=return_loss,rescale=rescale,**batch)
            if self.pending is not None or (hasattr(self.spatial,'live_transform')!=bool(rows)):
                raise ValueError('Missing history or a stale projection')
            return result
        finally:
            self.pending = None
            if hasattr(self.spatial,'live_transform'):
                del self.spatial.live_transform

    def _frame(self,frame,train):
        result = super()._frame(frame,train)
        if self.pending is not None:
            if train or torch.is_grad_enabled():
                raise ValueError('Only a detached earlier prediction may supply evidence')
            rows,poses = self.pending
            volume = result[0]
            if volume.is_cuda:
                volume = volume.half()
            self.spatial.live_transform = memory.History(self.rule,volume,rows,poses)
            self.pending = None
        return result

    def train_step(self,data,optimizer=None,**kwargs):
        result = super().train_step(data,optimizer,**kwargs)
        result['log_vars']['history_'+self.rule] = 1.
        return result


def restore(model,meta):
    arm = meta.get('mode')
    curve = meta.get('training') or ()
    if (arm not in ARMS or len(curve)!=ARMS[arm] or meta.get('epochs')!=len(curve)
            or (meta.get('details') or {}).get('experiment')!='v171'
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta.get('model')!=views.train.BASE_MODEL
            or any(r.get('epoch')!=i or r.get('history_'+arm)!=1.
                   or len([k for k in r if k.startswith('history_')])!=1
                   for i,r in enumerate(curve,1))):
        raise ValueError('Unmatched historical projection')
    model.set_history(arm)
