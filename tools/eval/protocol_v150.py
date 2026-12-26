"""Train the same prior and temporal paths under two RGB appearances.

Reflect the raster only while encoding. Invert the mapping on the feature
grid *before* the 2D prior and depth heads. The physical camera rays, all
targets and their temporal correspondences remain unchanged.
"""
from contextlib import nullcontext
from hashlib import sha256
import torch
from torch.utils.checkpoint import checkpoint

from tools.eval import train_camera_mini as train


ARMS = dict(longer=6,reflect=6)
SOURCES = (train.ar.adapter,)


def orientation(token,camera,seed,visit):
    """One standard and one mirrored encoding per two visits, in either order."""
    if not 0<=camera<6 or visit<0 or seed<0 or not token:
        raise ValueError('Expected a camera observation')
    key = f'{token}:{camera}:{seed}:{visit//2}'.encode()
    return bool((sha256(key).digest()[0]+visit)%2)


def reflect(tensor,mask):
    if (mask.shape!=(len(tensor),) or tensor.ndim!=4 or mask.dtype!=torch.bool or
            tensor.device!=mask.device):
        raise ValueError('Independent aligned flags per camera required')
    return torch.where(mask[:,None,None,None],tensor.flip(-1),tensor)


class Student(train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Bad training schedule')
        self.mirrored = arm=='reflect'
        self.seed = seed
        self.visits = {}
        self.active_mask = None

    def train_step(self,data,optimizer=None,**kwargs):
        if not self.training or self.active_mask is not None:
            raise ValueError('Expected an individual training step')
        flags = []
        for token in data['token']:
            n = self.visits.get(token,0)
            flags.extend(orientation(token,c,self.seed,n) for c in range(6))
            self.visits[token] = n+1
        if self.mirrored:
            self.active_mask = torch.tensor(flags,dtype=torch.bool,device=self.weights.device)
        try:
            return super().train_step(data,optimizer,**kwargs)
        finally:
            self.active_mask = None

    def _frame(self,frame,train):
        mask = getattr(self,'active_mask',None)
        if mask is None:
            return super()._frame(frame,train)
        rgb = reflect(frame.rgb,mask)
        with (torch.autocast('cuda',dtype=torch.bfloat16) if rgb.is_cuda else nullcontext()):
            if train and self.checkpointing and rgb.is_cuda:
                feat = checkpoint(self.encoder.encode,rgb,use_reentrant=False,return_scales=False)
            else:
                feat = self.encoder.encode(rgb,return_scales=False)
        return self.spatial.forward_frame(reflect(feat,mask),None,frame.points,
                                          batch_size=len(rgb)//6,return_aux=train)
