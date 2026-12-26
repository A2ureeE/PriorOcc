"""Spatially selective gradient directions from train-only SegFormer maps."""
from pathlib import Path
import torch
from tools.eval import train_camera_mini as train,ray_teacher_v148 as rays


ARMS = dict(local=3,ray=3,shift=3)
SOURCES = (rays,rays.city)


def attach(data,pack):
    ids,_ = train.b.scene_split(pack['scenes'],5)
    cache,sha = rays.city.load(Path('work_dirs/v106_teacher.pt'),ids,pack['gt_paths'])
    data.maps = {Path(pack['gt_paths'][i]).parent.name:rays.categories(cache[i][1])
                 for i in data.ids}
    if set(data.depth)!=set(data.maps) or len(data.maps)!=206 or data.split!='train':
        raise ValueError('Wrong train-only camera targets')
    data.teacher_sha256 = sha


class Student(train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Bad ray feedback mode')
        self.policy = arm

    def train_step(self,data,optimizer=None,**kwargs):
        if not self.training or self.projector.split!='train':
            raise ValueError('Feedback only in training')
        teacher = torch.cat([self.projector.maps[t] for t in data['token']]).to(self.weights.device)
        signal = rays.Feedback(teacher,self.policy)
        if getattr(self.spatial,'live_transform',None) is not None:
            raise ValueError('Overlapping supervision hooks')
        self.spatial.live_transform = signal
        try:
            result = super().train_step(data,optimizer,**kwargs)
            if signal.live<=0:
                raise ValueError('Missing active foreground paths')
            result['log_vars']['live_sites'] = signal.live/len(data['token'])
            return result
        finally:
            self.spatial.live_transform = None
