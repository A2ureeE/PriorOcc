"""Matched supervision under coverage and early semantic controls."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import explanation as law, camera
from tools.eval import train_v340 as base

driver,samples,learning = base.driver,base.samples,base.learning


class Study(base.Study):
    modes = ('blind','tight','visible','first','shift','second')
    files = (*base.Study.files,base.__file__,__file__,law.__file__)

    def initialize(self,net,arm):
        return super().initialize(net,'blind')

    def loss(self,net,clip,arm,check):
        if arm=='blind':
            return super().loss(net,clip,arm,check)
        hook = net.body.projection.net.register_forward_pre_hook(samples.assignment.shifted) if arm=='shift' else None
        try:
            raw,hint = learning.encode(net,clip.inputs,0)
        finally:
            if hook is not None:
                hook.remove()
        ids,y,w = [v.to(raw.device,non_blocking=True) for v in clip[2:5]]
        b = torch.arange(len(raw),device=raw.device)[:,None]
        z = raw.view(len(raw),-1,18)[b,ids].float()
        supported = law.supports(hint[b,camera.compact(ids)].half().float(),arm)
        value,absolute,relative = law.loss(z,y,w,supported)
        observed = supported.gather(2,y[:,:,None]).squeeze(-1)
        report = dict(residual=float(absolute),relative=float(relative),hits=int((observed&(y<17)).sum()),
                      nonempty=int((y<17).sum()))
        if check:
            direct,_ = base.prevalence.objective(z.detach(),y,w,'direct')
            driver.require(float(value.detach())<=float(direct)+1.e-5,'Unexpected profile loss')
        return value.new_zeros(()),value,report


if __name__=='__main__':
    driver.main(Study())
