"""Per-observation and per-batch prevalence controls at the shared projection."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import prevalence, factorization as samples, learning
from tools.eval import blocks_v331 as parts, train_v330 as driver, train_v337 as base


class Study(base.Study):
    modes = ('direct','empty','frame','batch','blind','shift')
    files = (*base.Study.files,__file__,prevalence.__file__)

    def initialize(self,net,arm):
        if arm=='blind':
            return samples.assignment.spatial(net,lambda key:parts.block(key)=='space')
        return super().initialize(net,arm)

    def loss(self,net,clip,arm,check):
        hook = net.body.projection.net.register_forward_pre_hook(samples.assignment.shifted) if arm=='shift' else None
        try:
            raw,hint = learning.encode(net,clip.inputs,0)
        finally:
            if hook is not None:
                hook.remove()
        ids,y,w = [v.to(raw.device,non_blocking=True) for v in clip[2:5]]
        spatial,bonus = samples.predict(net,raw,hint,ids)
        z = spatial if arm=='blind' else spatial+bonus
        mode = 'frame' if arm in ('blind','shift') else arm
        result,error = prevalence.objective(z,y,w,mode)
        report = dict(residual=float(error))
        if check:
            usual,_ = prevalence.objective(z.detach(),y,w,'direct')
            driver.require(float(result.detach())<=float(usual)+1.e-5,'Intercept failed to lower the loss')
            report['direct'] = float(usual)
        return result.new_zeros(()),result,report


if __name__=='__main__':
    driver.main(Study())
