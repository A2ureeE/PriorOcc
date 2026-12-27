"""Write one class-conditioned depth marginal into the existing near/far lift."""
from typing import NamedTuple
import torch
from tools.eval import transport_v292 as visual, fit_v294 as fit

x,t,field = visual.x,visual.t,visual.field
o,m = x.o,fit.model
MODES = {'full':('full','normal'),'shared':('shared','normal'),
         'noempty':('noempty','normal'),'displaced':('displaced','normal'),
         'clear':('clear','normal'),'roll':('roll','normal'),
         'average':('full','average'),'uniform':('full','uniform'),
         'change':('full','change'),'shift':('full','shift'),'ignore':('full','ignore')}


class Packet(NamedTuple):
    material: object
    camera: field.Camera
    support: visual.Support


def prepare(net,image,k,e):
    mat,camera = field.decompose(net,fit.occupancy.model_defs.NoPrior(),image,k,e)
    active = visual.restrict(mat.sites,mat.physical,mat.valid,mat.loc)
    return Packet(mat,camera,active)


def reassign(packet,student,mode,check=False):
    cam = packet.camera
    i,b,mass = m.law(student,cam.image,cam.direction,cam.origin,cam.p,packet.support.valid,mode,check)
    new = m.marginal(cam.p,i,b,mass)
    if check:
        torch.testing.assert_close(new.sum(1),cam.p.sum(1),rtol=5.e-5,atol=3.e-6)
        if mode=='flat':
            torch.testing.assert_close(new,cam.p,atol=1.e-6,rtol=1.e-5)
        if new.min()<0 or not torch.equal(new[~packet.support.valid],cam.p[~packet.support.valid]):
            raise ValueError('Invalid visual relocation')
    return new,(i,b,mass)


def project(packet,depth=None):
    mat = packet.material
    if depth is not None:
        updated = o.images(depth,mat.p.shape)
        rgb = t.space.pool(mat.sites,updated,mat.x)*mat.scale[:,None,None,None]
        mat = mat._replace(p=updated,original=rgb)
    return field.visual.distribute(mat,'blind')


def trace(packet,allocation):
    # Use the shared projection mask. At the few boundary-rounding sites
    # withheld from visual transport the unaltered RGB base still contributes.
    i,b,mass = allocation
    updated = m.marginal(packet.camera.p,i,b,mass)
    return field.m.aggregate(updated,packet.camera.site,i,b,mass).half()


def distance_summary(p,new,valid,y,allocation):
    """Training-side diagnostic, only after prediction. Unknown is a separate category."""
    if y.shape!=p.shape or y.dtype!=torch.uint8:
        raise ValueError('Expected a per-camera ray label volume')
    i,b,v = allocation
    truth = y[i,b].long()
    rows = torch.arange(len(i),device=i.device)
    score = v[rows,truth.clamp_max(16)]*(truth<17)
    values = torch.stack((p[i,b],new[i,b],score),1)
    label = truth.clamp_max(18)
    group = values.new_zeros(19,3).index_add_(0,label,values)
    moved = .5*((p-new).abs()*valid).sum()
    return torch.cat((group.flatten(),moved[None]))
