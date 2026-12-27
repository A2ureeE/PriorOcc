"""Causal registration of a single observation carried from past frames.

Both readouts see the independent new frame. Only the previous slot is
recurrent. The motion detector never sees the propagated state.
"""
import torch
from tools.eval import stream_v308 as live, memory_v307 as state

engine,route,t = live.engine,live.route,live.t


class Stream(live.Stream):
    def __init__(self,model,mode='equal',**kwargs):
        if mode not in ('equal','image'):
            raise ValueError('Use registered equal evidence or the 2D selection rule')
        self.mode = mode
        super().__init__(model,**kwargs)

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=None):
        logits,shift,cue,pose,cold = self.measure(rgb,inputs,self.seed if seed is None else seed,keep=True)
        now = live.fast.ev.adjust(logits,shift)
        prev = now if cold else self.previous
        links,maps = self.trajectories(inputs,pose)
        second = None
        if links is None:
            labels = t.kernel.predict((prev,now),pose,self.clock,first=cold)
        else:
            first = engine.sparse.transfer(now,links[0])
            second = engine.sparse.transfer(prev,links[1],True)
            labels = route.predict(prev,now,maps,self.clock,first,second)
            if self.inspect:
                self.checks.append([engine.check_plan(now,links[0],first,False),
                                    engine.check_plan(prev,links[1],second,True)])
        if cold:
            self.previous = now
        else:
            if maps is None:
                maps = route.trajectory(pose,200,200,now.device)
            self.previous = state.update(now,prev,cue,maps[0,1],second,self.mode)
            if self.inspect:
                state.check(self.previous,now,prev,cue,maps[0,1],second,self.mode)
        return labels
