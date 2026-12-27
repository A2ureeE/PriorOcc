"""Spatial training from unbiased sites under alternative pair likelihood factorizations."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import factorization as method, learning
from tools.eval import blocks_v331 as parts, train_v330 as driver


class Study(driver.Trial):
    modes = method.MODES
    files = (__file__,method.__file__,method.assignment.__file__,parts.__file__)

    def clips(self,train,seed,arm):
        return method.Dataset(train,seed)

    def initialize(self,net,arm):
        return method.assignment.spatial(net,lambda key:parts.block(key) in ('space','student'))

    def loss(self,net,clip,arm,check):
        raw,hint = learning.encode(net,clip.inputs,0)
        ids,y,w,other,remote = [v.to(raw.device,non_blocking=True) for v in clip[2:]]
        z,bonus = method.predict(net,raw,hint,ids)
        content,location = method.decompose(z,bonus,y,other,remote,arm)
        details = dict(pairs=int((y!=method.exchange(y,other)).sum()//2),
                       reassigned=int((other!=remote).sum()//2))
        if check:
            with torch.no_grad():
                p = net.observation.select(raw[0],hint[0].half(),ids[0])
                err = float((p-(z[0]+bonus[0]).softmax(-1)).abs().max())
                ordinary = -(z+bonus).log_softmax(-1).gather(2,y[:,:,None]).squeeze(-1)
                check_location = method.assignment_loss(z,y,other)
                loss_error = float((ordinary-content-check_location).abs().max())
                driver.require(err<1.e-5 and loss_error<1.e-5,'Incorrect probability identity')
                details.update(correction=err,identity=loss_error)
        return (content*w).mean(),(location*w).mean(),details


if __name__=='__main__':
    driver.main(Study())
