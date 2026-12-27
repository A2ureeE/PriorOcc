"""A causal camera-to-occupancy stream from an M1 checkpoint and one small bundle.

The optional verifier runs the unfused operators on identical inputs. Neither
training masks nor trajectory archives are accessed by this stream.
"""
from pathlib import Path

import torch
from torch.nn import functional as F

from projects.priorocc31 import camera, model as learned
from tools.eval import stream_v309 as reference, fast_v321 as fast

live, state = reference.live, reference.state
engine, route, t = live.engine, live.route, live.t
ROOT = Path('experiment_reports/v321_model')


def preconvert(camera_model):
    """Both methods use FP16 autocast here. Avoid casting the same weights on every frame."""
    for name,layer in camera_model.named_modules():
        if name=='depth' or name.startswith('projection.'):
            continue
        if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear)):
            layer.half()
    return camera_model


class Stream(live.Stream):
    def __init__(self, source, root=ROOT, seed=0, device='cuda', inspect=False, fused=True, prepared=False):
        self.prepared = prepared
        self.source, self.fused = Path(source), fused
        self.verification = []
        super().__init__(None,seed=seed,device=device,root=root,inspect=inspect)

    @torch.inference_mode()
    def configure(self,seed):
        net = learned.Network(replay=False).load_bundle(self.source,self.root,seed).eval()
        self.motion = net.motion.cpu().numpy().copy()
        self.net = net.to(self.device, memory_format=torch.channels_last)
        self.model = self.net.body
        if self.prepared:
            preconvert(self.model)
        self.seed = seed
        self.student = self.model.projection
        self.beta = self.student.channel.tanh().contiguous()
        self.bonus = F.pad(2.*(self.net.observation.weight/2.).tanh(),(0,1)).contiguous()
        self.clock = self.net.clock.tables()
        self.metadata = learned.digest(self.root/f'model{seed}.npz')
        self.reset()

    def observe_camera(self,rgb,inputs,seed):
        if (rgb.device.type!='cpu' or rgb.dtype!=torch.uint8 or rgb.shape!=(6,256,704,3)
                or seed!=self.seed):
            raise ValueError('Expected a six-camera CPU image and the configured model')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        pose,cold = live.reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None:
            raise ValueError('Start at the first observation')
        frame = rgb.to(self.device,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.float16):
            feature,layer = self.model.encoder(camera.normalize(frame[None]),False)
        second = not cold and inputs[3][0]==0.
        keep = self.inspect or not self.fused or second
        grid,shift,cue = self.grid(feature.float(),layer.float(),k,e,keep=keep)
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        if self.fused:
            now,packet = fast.observe(raw,shift)
        if self.inspect or not self.fused:
            ref = live.fast.ev.adjust(raw,shift)
            original = live.reference.columns.compact(raw.float().softmax(-1).half().contiguous())
            if self.fused:
                changed = int((packet[...,0]!=original[...,0]).sum())
                dp = float((packet[...,1:]-original[...,1:]).abs().max())
                dq = float((now-ref).abs().max())
                if changed>2 or dp>.002 or dq>.0005 or not torch.isfinite(now).all():
                    raise ValueError(('Spatial shortcut differs',changed,dp,dq))
                self.verification.append(dict(codes=changed,packet=dp,posterior=dq))
            else:
                now,packet = ref,original
        self.host[self.slot].copy_(packet,non_blocking=True)
        self.ready.record()
        return now,pose,cold,cue

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=None):
        now,pose,cold,cue = self.observe_camera(rgb,inputs,self.seed if seed is None else seed)
        prev = now if cold else self.previous
        links,maps = self.trajectories(inputs,pose)
        if links is None:
            labels = t.kernel.predict((prev,now),pose,self.clock,first=cold)
            if cold:
                self.previous = now
            else:
                maps = route.trajectory(pose,200,200,now.device)
                self.previous = state.update(now,prev,cue,maps[0,1],None)
            return labels
        first = engine.sparse.transfer(now,links[0])
        second = engine.sparse.transfer(prev,links[1],True)
        if self.fused:
            labels,self.previous = fast.predict(prev,now,maps,self.clock,first,second)
        if not self.fused or self.inspect:
            direct = route.predict(prev,now,maps,self.clock,first,second)
            saved = state.update(now,prev,cue,maps[0,1],second)
            if self.fused:
                error = float((self.previous-saved).abs().max())
                changes = int((labels!=direct).sum())
                if error>.0005 or changes>2 or not torch.isfinite(self.previous).all():
                    raise ValueError(('Inconsistent recurrence',error,changes))
                self.verification[-1].update(state=error,labels=changes)
            else:
                labels,self.previous = direct,saved
        if self.inspect:
            self.checks.append([engine.check_plan(now,links[0],first,False),
                                engine.check_plan(prev,links[1],second,True)])
        return labels
