"""Reassign an RGB channel to any number of depths using a conditional class field."""
from typing import NamedTuple
import torch
from tools.eval import channel_v299 as channels

field,m,x = channels.field,channels.m,channels.x
ARMS = ('joint','wrong','depth')


class Data(NamedTuple):
    grid: torch.Tensor
    cue: torch.Tensor
    image: torch.Tensor
    ray: torch.Tensor
    column: torch.Tensor
    mass: torch.Tensor
    amount: torch.Tensor
    beta: torch.Tensor
    phi: torch.Tensor
    code: dict


def adjust(ray,budget,q,weight,nrays):
    """Return a zero-sum change per ray AND channel. Avoid dividing by tiny atoms."""
    if (ray.ndim!=1 or budget.shape!=(len(ray),weight.shape[1]) or q.shape!=(len(ray),weight.shape[0])
            or ray.dtype not in (torch.int32,torch.int64)):
        raise ValueError('Invalid registered class conditional')
    # Normalize across all distances using the original per-channel mass.
    # exp(0)-1 is exactly zero, important for the identity ablation.
    scale = q @ torch.expm1(2.*torch.tanh(.5*weight))
    delta = budget*scale
    total = budget.new_zeros(nrays,budget.size(1)).index_add_(0,ray,budget)
    summed = delta.new_zeros(total.shape).index_add_(0,ray,delta)
    ratio = (summed/(total+summed).clamp_min(1.e-25)).index_select(0,ray)
    return delta-(budget+delta)*ratio


def probability(data,name,device):
    code = data.code[name].to(device,dtype=torch.float32)
    ray = data.ray.to(device)
    phi = data.phi.to(device,dtype=torch.float32)
    z = code[:,0].index_select(0,ray)
    slopes = code[:,1:].index_select(0,ray)
    return (z+torch.bmm(phi[:,None,:],slopes).squeeze(1)).softmax(1)


def compact(data):
    return Data(data.grid.half().cpu(),data.cue.half().cpu(),data.image.half().cpu(),data.ray.int().cpu(),
                data.column.int().cpu(),data.mass.cpu(),data.amount.cpu(),data.beta.cpu(),data.phi.half().cpu(),
                {k:v.half().cpu() for k,v in data.code.items() if k in ARMS})


def write(data,name,weight,check=False,override=None):
    dev = weight.device
    q = probability(data,name,dev) if override is None else override
    ray,col = data.ray.to(dev),data.column.to(dev)
    image = data.image.to(dev,dtype=torch.float32)
    budget = data.mass.to(dev)[:,None]+data.amount.to(dev)[:,None]*data.beta.to(dev)[None,:]
    change = adjust(ray,budget,q,weight,len(image))
    if check:
        assert_valid(q,budget,change,ray,len(image))
    feat = image.index_select(0,ray)*change
    delta = feat.new_zeros(40000,64).index_add_(0,col,feat)
    grid = data.grid.to(dev,dtype=torch.float32)
    return grid+delta.T.reshape_as(grid)


def assert_valid(q,budget,change,ray,size):
    if not torch.isfinite(change).all() or (budget+change).min() < -1.e-6 or q.min()<0:
        raise ValueError('Invalid redistribution')
    torch.testing.assert_close(q.sum(1),torch.ones_like(q[:,0]),atol=3.e-5,rtol=1.e-5)
    total = budget.new_zeros(size,budget.shape[1]).index_add_(0,ray,change)
    torch.testing.assert_close(total,torch.zeros_like(total),rtol=0.,atol=5.e-6)


def prepare(net,frame,students,constant,check=False,reverse=False):
    mat,cam = field.decompose(net,channels.trained.occupancy.model_defs.NoPrior(),*frame)
    grid = field.visual.distribute(mat,'blind')
    ray,bin_,col,valid = channels.geom.restrict(mat.sites,mat.physical,mat.valid,mat.loc)
    x0 = x.o.flatten(mat.x)
    plan = field.visual.companion.pair(cam.p*mat.physical,mat.z.softmax(1),x0,
                                       field.visual.lift.VIEW,'blind').allocation
    p = cam.p*valid
    a = channels.balance(p,plan.share)
    cue = field.trace('height',mat,cam,students['height'],check)
    u = x0.new_zeros((len(x0),17))
    u[:,0] = 1.
    mass,amount = (v[ray,bin_]*mat.scale.view(1) for v in (p,a))
    base = channels.Frame(grid,cue,x0,ray,col,amount,{'constant':u})
    source = channels.write(base,'constant',constant)
    code = {}
    phi = m.coordinates(cam.p,cam.direction[:,2],cam.origin,'height')[ray,bin_]
    shifted = m.shift(cam.image)
    for key in (*ARMS,'shift') if reverse else ARMS:
        model = students['displaced' if key=='wrong' else 'height']
        visual = {'joint':cam.image,'wrong':shifted,'depth':torch.zeros_like(cam.image),
                  'shift':shifted}[key]
        z,slopes = model.parameters_at(visual,cam.direction)
        code[key] = torch.cat([z[:,None],slopes],1)
    data = Data(source,cue,x0,ray,col,mass,amount,constant[0].tanh(),phi,code)
    if check:
        torch.testing.assert_close(write(data,'joint',torch.zeros_like(constant),True),source,atol=0.,rtol=0.)
    swapped = None
    if reverse:
        q = probability(data,'joint',grid.device)
        w = p[ray,bin_,None]
        joint = m.reverse_mass(p,valid,ray,bin_,q*w)
        length = joint.sum(1,keepdim=True)
        swapped = torch.where(length>0.,joint/length.clamp_min(1.e-30),q)
        if check:
            def integrate(value):
                return q.new_zeros((len(x0),17)).index_add_(0,ray,w*value)
            torch.testing.assert_close(integrate(swapped),integrate(q),atol=4.e-6,rtol=1.e-5)
    return data,grid,swapped
