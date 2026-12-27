"""Pre-lift interventions. Range, height and all controls use the same clock."""
from typing import NamedTuple
import torch
from tools.eval import fit_v290 as fits, cross_v264 as control, train_v270 as dev

x,f,m = fits.x,fits.f,fits.model
visual = control.visual
require = fits.require
ARMS = ('legacy','oldflat','flat','range','height','height_mean','height_reverse','height_image',
        'height_wrong','displaced','clear','roll')


class Camera(NamedTuple):
    image: torch.Tensor
    direction: torch.Tensor
    origin: torch.Tensor
    p: torch.Tensor
    valid: torch.Tensor
    site: torch.Tensor


def register(mat,pyramid,k,e):
    return Camera(x.o.flatten(pyramid),f.directions(k,e).reshape(-1,3),e.reshape(6,4,4)[:,2,3].repeat_interleave(704),
                  x.o.flatten(mat.p),mat.valid,mat.loc)


def decompose(net,prior,frame,k,e):
    base,other = control.prev.separate(frame)
    mat = visual.lift.obtain(net,lambda _,xyz:prior(other,xyz),base,k,e)
    return mat,register(mat,other,k,e)


def joint(arm,prior,sensors,check=False):
    mode = {'height_mean':'independent','height_reverse':'reverse','height_image':'image'}.get(arm,'joint')
    image = m.shift(sensors.image) if arm=='height_wrong' else sensors.image
    return m.joint(prior,image,sensors.direction,sensors.origin,sensors.p,sensors.valid,mode,check)


def trace(arm,mat,sensors,prior,check=False):
    if arm=='legacy':
        return mat.field
    if arm=='oldflat':
        return x.tr.reduce(sensors.p,mat.valid,mat.loc,mat.z,mat.a,'independent',2).half()
    i,d,mass = joint(arm,prior,sensors,check)
    field = m.aggregate(sensors.p,mat.loc,i,d,mass).half()
    if check:
        torch.testing.assert_close(field[:,17:],mat.field[:,17:],atol=.005,rtol=.001)
    return field


def load(arm,fold,train,hold,root=fits.ROOT,device='cuda'):
    kind = arm.split('_')[0]
    if arm in ('legacy','oldflat'):
        return None
    return fits.open_model(kind,fold,train,hold,root,device)


def reference(fold,train,hold,device='cuda'):
    return (dev.load('center',device=device) if fold==-1 else
            fits.v.load('center',fold,train,hold,device=device))


class View:
    """Group one intervention with its old visual branch for paired refitting."""
    factor = 2
    def __init__(self,net,old,new,arm):
        require(arm in ARMS,'Unknown categorical field')
        self.net,self.old,self.new,self.arm = net,old,new,arm
        self.inspected = False

    def __call__(self,image,k,e):
        mat,sensors = decompose(self.net,self.old,image,k,e)
        hint = trace(self.arm,mat,sensors,self.new,not self.inspected)
        bev = visual.distribute(mat,'blind')
        self.inspected = True
        return self.net.spatial(bev)[0],hint
