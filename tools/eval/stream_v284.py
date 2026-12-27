"""One-pass M1 with correlated image features, early class evidence and motion."""
import numpy as np
import torch
from tools.eval import stream_v278 as previous, link_v284 as link
from tools.eval import columns_v284 as columns, route_v280 as route, exchange_v280 as exchange

t,st,require = previous.t,previous.st,previous.require


class Stream(previous.Stream):
    def __init__(self,model,device='cuda',inspect=False):
        self.history = link.History()
        self.inspect = inspect
        self.disagreement = []
        super().__init__(model,'prior',device)

    def reset(self):
        super().reset()
        self.history.clear()

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=0):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'Expect one six-camera RGB frame')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        pose,cold = st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None or seed!=self.seed:
            raise ValueError('No compatible previous frame')
        with torch.autocast('cuda',dtype=torch.float16):
            frame = rgb.to(self.device,non_blocking=True)
            base,layer = previous.taps.features(self.model,frame,('pyramid',))
        grid,cue = self.grid(base.float(),layer['pyramid'].float(),k,e,seed)
        with torch.autocast('cuda',dtype=torch.float16):
            logits = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        uncorrected = logits.float().softmax(-1).half().contiguous()
        packet = columns.compact(uncorrected)
        now = previous.ev.adjust(logits,cue)
        before = now if cold else self.previous
        if self.inspect:
            prob = uncorrected.float()
            hard = prob.argmax(-1)
            act = prob[:,:,:,exchange.MOBILE]
            ref = link.reference(dict(labels=hard[None].cpu().numpy(),
                        peak=act.amax(2).half()[None].cpu().numpy(),
                        height=act.sum(-1).half()[None].cpu().numpy()))
            err = np.abs(packet.cpu().numpy().astype('f')-ref)
            require(err[:,:,:9].max()==0. and err[:,:,9:].max()<=.0005,'Mismatched actor extraction')
            self.disagreement.append(float(err.max()))
        move = self.history.consume(packet.cpu().numpy(),*inputs[2:])
        if move is None:
            label = t.kernel.predict((before,now),pose,self.heads[seed],first=cold)
        else:
            maps = route.trajectory(pose,200,200,now.device)
            plan = exchange.prepare(move).to(now.device)
            updated = exchange.redistribute(now,plan)
            label = route.predict(before,now,maps,self.heads[seed],updated)
            if self.inspect:
                ref = t.kernel.predict((before,now),pose,self.heads[seed])
                require(torch.equal(ref[0],label[0]),'Current mask changed')
        self.previous,self.seed = now,seed
        return label
