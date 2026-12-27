"""Separate class ownership from common per-ray corrections without a second camera network."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import assignment as local, learning
from tools.eval import blocks_v331 as parts, train_v330 as driver


class Study(driver.Trial):
    modes = local.MODES
    files = (__file__,local.__file__,parts.__file__)

    def clips(self,train,seed,arm):
        return local.Dataset(train,seed)

    def initialize(self,net,arm):
        return local.spatial(net,lambda name:parts.block(name)=='space')

    def loss(self,net,clip,arm,check):
        hook = net.body.projection.net.register_forward_pre_hook(local.shifted) if arm=='shift' else None
        try:
            raw,hint = learning.encode(net,clip.inputs,0)
        finally:
            if hook is not None:
                hook.remove()
        ix,y,shuffle,active = [v.to(raw.device,non_blocking=True) for v in clip[2:]]
        a,b = local.scores(raw,ix,y)
        loss = local.conditional(a,b,arm,shuffle)
        weight = active.float()
        if arm in ('image','shift'):
            weight = weight*(1.+local.evidence(net,hint,ix,y))
        weight = weight/weight.sum(1,keepdim=True).clamp_min(1.)
        moved = shuffle!=torch.arange(shuffle.shape[1],device=raw.device)
        details = dict(pairs=int(active.sum()),reassigned=int((active&moved).sum()))
        if check:
            if not (a[active].isfinite().all() and b[active].isfinite().all()):
                raise FloatingPointError('Bad logit pair')
            with torch.no_grad():
                base = net.observation.select(raw[0],hint[0].half(),ix[0].flatten()).float()
                label = y[0,:,None,:].expand(-1,2,-1)
                selected = base.view(-1,2,18).log().gather(-1,label)
                difference = selected[:,0,0]+selected[:,1,1]-selected[:,0,1]-selected[:,1,0]
                error = (a[0]+b[0]-difference).abs().max()
                driver.require(error<1.e-4,'Pair prior failed to cancel')
                details['max_error'] = float(error)
        result = (loss*weight).sum(1).mean()
        return result.new_zeros(()),result,details


if __name__=='__main__':
    driver.main(Study())
