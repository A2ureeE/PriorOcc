"""Faster transport of the two v28.5 observations, one live frame at a time."""
import numpy as np
import torch
from tools.eval import stream_v289 as reference, arrival_v293 as sparse
from tools.eval import compact_v293 as fast

base,route = reference.previous,reference.route
t,require = reference.t,reference.require


def check_plan(vol,track,update,past):
    current = reference.mixture.transfer(vol,reference.mixture.prepare(track,'split',past).to(vol.device))
    mask = current.lookup>=0
    require(torch.equal(mask,update.lookup>=0),'Sparse destination support changed')
    if not len(update.field):
        require(not len(current.field),'Lost all motion')
        return 0.,0.
    a = current.field[current.lookup[mask].long()]
    b = update.field[update.lookup[mask].long()]
    err = (a.float()-b.float()).abs().max().item()
    norm = (b.float().sum(2)-1.).abs().max().item()
    require(err<=.0005 and norm<.001 and b.min()>=0.,'Transport or normalization error')
    return err,norm


class Stream(base.Stream):
    def __init__(self,model,device='cuda',inspect=False):
        fast.build()
        self.history = fast.History()
        self.host = torch.empty((200,200,25),dtype=torch.float16,pin_memory=True)
        self.ready = torch.cuda.Event()
        self.checks = []
        self.inspect = inspect
        super().__init__(model,'prior',device)

    def reset(self):
        super().reset()
        self.history.clear()

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=0):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'One six-view observation is required')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        pose,cold = reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None or seed!=self.seed:
            raise ValueError('No compatible previous frame')
        with torch.autocast('cuda',dtype=torch.float16):
            frame = rgb.to(self.device,non_blocking=True)
            feature,layer = base.taps.features(self.model,frame,('pyramid',))
        grid,cue = self.grid(feature.float(),layer['pyramid'].float(),k,e,seed)
        with torch.autocast('cuda',dtype=torch.float16):
            logits = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        uncorrected = logits.float().softmax(-1).half().contiguous()
        packet = reference.columns.compact(uncorrected)
        self.host.copy_(packet,non_blocking=True)
        self.ready.record()
        now = base.ev.adjust(logits,cue)
        prev = now if cold else self.previous
        raw,gaps = inputs[2:]
        maps = route.trajectory(pose,200,200,now.device) if gaps[0]>0. else None
        self.ready.synchronize()
        tracks = self.history.step(self.host.numpy(),raw,gaps)
        if tracks is None:
            require(maps is None,'Motion before observing three frames')
            labels = t.kernel.predict((prev,now),pose,self.heads[seed],first=cold)
        else:
            first = sparse.transfer(now,tracks[0])
            second = sparse.transfer(prev,tracks[1],True)
            labels = route.predict(prev,now,maps,self.heads[seed],first,second)
            if self.inspect:
                self.checks.append([check_plan(now,tracks[0],first,False),check_plan(prev,tracks[1],second,True)])
                frozen = route.predict(prev,now,maps,self.heads[seed],reference.mixture.blank(now),second)
                require(torch.equal(labels[0],frozen[0]),'Future changed the present')
        self.previous,self.seed = now,seed
        return labels
