"""Condition a bounded per-channel depth redistribution on semantic contrast."""
from typing import NamedTuple
import torch
from tools.eval import transport_v292 as geom, fit_v294 as trained

field,m,x = geom.field,geom.m,geom.x
ARMS = ('joint','mean','wrong','constant')


class Frame(NamedTuple):
    grid: torch.Tensor
    cue: torch.Tensor
    image: torch.Tensor
    ray: torch.Tensor
    column: torch.Tensor
    amount: torch.Tensor
    vectors: dict


def balance(p,share):
    """Far coefficient minus expectation, with zero remainder for degenerate rays."""
    a = field.visual.companion.d.allocate(p,share,'far')
    # Remove cancellation error for one-sided or nearly empty supports.
    u,v = a.clamp_min(0.),(-a).clamp_min(0.)
    s,t = u.sum(1,keepdim=True),v.sum(1,keepdim=True)
    common = torch.minimum(s,t)
    return u*(common/s.clamp_min(1.e-20))-v*(common/t.clamp_min(1.e-20))


def summarize(ray,weight,prob,num):
    if prob.shape!=(len(ray),17) or weight.shape!=ray.shape:
        raise ValueError('Unmatched semantic support')
    amount = weight.new_zeros(num).index_add_(0,ray,weight.abs())
    total = prob.new_zeros((num,17)).index_add_(0,ray,prob*weight[:,None])
    return total/amount[:,None].clamp_min(1.e-12)


def describe(camera,net,row,depth,amount,wrong=False):
    shifted = net.kind=='displaced' or wrong
    image = m.shift(camera.image) if shifted else camera.image
    z,a,phi = net.field(image,camera.direction,camera.origin,camera.p)
    q = m.evaluate(z,a,phi,row,depth).softmax(1)
    return summarize(row,amount,q,len(z)),q


def prepare(net,frame,students,check=False,shift=False):
    mat,cam = field.decompose(net,trained.occupancy.model_defs.NoPrior(),*frame)
    grid = field.visual.distribute(mat,'blind')
    rows,bins,column,valid = geom.restrict(mat.sites,mat.physical,mat.valid,mat.loc)
    appearance = x.o.flatten(mat.x)
    plan = field.visual.companion.pair(cam.p*mat.physical,mat.z.softmax(1),appearance,
                                       field.visual.lift.VIEW,'blind').allocation
    mass = cam.p*valid
    a = balance(mass,plan.share)
    source = a[rows,bins]
    h,q = describe(cam,students['height'],rows,bins,source)
    mean = summarize(rows,mass[rows,bins],q,len(mass))
    design = dict(joint=h,mean=mean)
    constant = torch.zeros_like(h)
    constant[:,0] = 1.
    design['constant'] = constant
    if 'displaced' in students:
        design['wrong'] = describe(cam,students['displaced'],rows,bins,source)[0]
    if shift:
        design['shift'] = describe(cam,students['height'],rows,bins,source,True)[0]
        design['reverse'] = -h
    # All treatments use the same image student in the final class likelihood.
    cue = field.trace('height',mat,cam,students['height'],check)
    if check:
        zero = torch.zeros_like(a[:,0])
        torch.testing.assert_close(a.sum(1),zero,rtol=0.,atol=3.e-6)
        if (a.abs()-mass).amax()>2.e-6 or h.abs().sum(1).amax()>1.0001 or not torch.isfinite(h).all():
            raise ValueError('Channel mass conservation violated')
        torch.testing.assert_close(a[~valid],torch.zeros_like(a[~valid]))
        torch.testing.assert_close(h.sum(1),zero,rtol=0.,atol=2.e-5)
    return Frame(grid,cue,appearance,rows,column,source*mat.scale.view(1),design)


def compact(frame):
    half = lambda a:a.half().cpu()
    return Frame(half(frame.grid),half(frame.cue),half(frame.image),frame.ray.int().cpu(),
                 frame.column.int().cpu(),frame.amount.cpu(),{k:half(v) for k,v in frame.vectors.items()})


def vector(image,feature,weight):
    if image.shape!=(len(feature),64) or feature.shape[1]!=17 or weight.shape!=(17,64):
        raise ValueError('Expected one 64-channel appearance and 17-class direction per ray')
    return torch.tanh(feature@weight)*image


def write(frame,arm,weight):
    dev = weight.device
    vec = vector(frame.image.to(dev,dtype=torch.float32),frame.vectors[arm].to(dev,dtype=torch.float32),weight)
    idx = frame.ray.to(dev)
    col = frame.column.to(dev)
    ray = vec.index_select(0,idx)*frame.amount.to(dev)[:,None]
    correction = ray.new_zeros((40000,64)).index_add_(0,col,ray)
    ref = frame.grid.to(dev,dtype=torch.float32)
    return ref+correction.T.reshape_as(ref)
