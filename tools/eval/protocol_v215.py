"""Three replays instead of six, with an independent full-replay replication."""
from tools.eval import cubic_v215 as registered, protocol_v204 as replay

ARMS = dict(repeat_dense=6,**replay.ARMS)
PROTOCOL = 'strong_rgb_camera_vjp'
SOURCES = (registered,*registered.SOURCES,replay,*replay.SOURCES)
COMPARISONS = registered.COMPARISONS
verify_inputs = registered.verify_inputs


def identity(arm,sources):
    if arm not in ARMS:
        raise ValueError('Unsupported selection')
    return dict(**registered.identity(sources),views_per_replay=6 if arm=='repeat_dense' else 3)


def windows(pack,split,arm,sources):
    identity(arm,sources)
    return registered.windows(pack,split,arm,sources)


class Student(replay.Student):
    def configure(self,arm,seed):
        if self.projector is not None and (self.projector.policy!=arm or not self.projector.reverse
                or self.projector.grid!='cubic'):
            raise ValueError('Unregistered training inputs')
        if arm=='repeat_dense':
            replay.views.Student.configure(self,'reflect',seed)
            self.arm,self.draw = arm,None
        else:
            super().configure(arm,seed)

    def _frame(self,frame,train):
        if getattr(self,'arm',None)=='repeat_dense':
            return replay.views.Student._frame(self,frame,train)
        return super()._frame(frame,train)

    def train_step(self,data,optimizer=None,**kwargs):
        if self.arm=='repeat_dense':
            result = replay.views.Student.train_step(self,data,optimizer,**kwargs)
            result['log_vars'][self.arm] = 1.
            return result
        return super().train_step(data,optimizer,**kwargs)


def restore(model,meta):
    registered.check_metadata(meta)
    rows = meta.get('training') or ()
    arm = meta.get('mode')
    details = meta.get('details') or {}
    if (arm not in ARMS or details.get('experiment')!='v215' or details.get('protocol')!=PROTOCOL
           or meta.get('model')!=replay.views.train.BASE_MODEL or meta.get('epochs')!=len(rows)
           or any(details.get(k)!=v for k,v in identity(arm,details['inputs']).items())
           or len(rows)!=ARMS[arm] or model.projector is not None or meta.get('teacher') is not None
           or not meta.get('use_history') or meta.get('temporal_objective')!='independent'
           or any(row.get('epoch')!=i or row.get(arm)!=1. or sum(k in ARMS for k in row)!=1
                  for i,row in enumerate(rows,1))):
        raise ValueError('Unmatched strong replay metadata')
    model.configure(arm,meta['seed'])
