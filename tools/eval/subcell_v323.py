"""Subcell positions of calibrated semantic votes on the original camera rays."""
from typing import NamedTuple
import numpy as np
import torch
from tools.eval import lifetime_v320 as base, channel_v299 as layer

field, model = layer.field,layer.m
MODES = ('refit','depth','category','independent','displaced','difference','reverse')
EVIDENCE = ('depth','category','independent','displaced')


class Rays(NamedTuple):
    site: torch.Tensor
    xyz: torch.Tensor
    local: torch.Tensor
    mass: torch.Tensor
    votes: dict


def center(ids, size=1):
    if size not in (1,2):
        raise ValueError('Use the native cell or its direct parent')
    index = torch.stack((ids//3200, ids//16%200, ids%16),dim=1)//size
    return (index.float()+.5)*(.4*size)+index.new_tensor([-40.,-40.,-1.],dtype=torch.float32)


def observe(net,frame,visual,check=False):
    pupils,heads,constant,motion = visual
    pack = layer.prepare(net,frame,pupils,check)
    raw = net.spatial(layer.write(pack,'constant',constant))[0]
    _,cam = field.decompose(net,layer.trained.occupancy.model_defs.NoPrior(),*frame)
    xyz = field.x.t.space.frustum(*frame[-2:]).permute(0,2,3,1,4).reshape(-1,88,3)
    votes = {}
    for key,arm in (('category','height'),('independent','height_mean'),('displaced','displaced')):
        r,d,votes[key] = field.joint(arm,pupils[arm.split('_')[0]],cam,check)
    ids = cam.site[r,d]
    points = xyz[r,d]
    fractional = points-center(ids)
    if check:
        if (fractional.abs()>.2001).any() or not torch.isfinite(fractional).all():
            raise ValueError('Addressed rays outside the native voxel')
        full = model.aggregate(cam.p,cam.site,r,d,votes['category']).half()
        torch.testing.assert_close(full,pack.cue,atol=.001,rtol=.001)
    return raw,pack.cue,Rays(ids,points,fractional.clamp(-.2,.2),cam.p[r,d],votes)


def offset(rays,labels):
    """labels are the observed class of each active column, or -1 for no actor."""
    col = rays.site//16
    active = labels[col]>=0
    focus = col[active]
    cls = labels[focus]
    delta = rays.local[active,:2]
    mass = [rays.mass[active]]
    for k in EVIDENCE[1:]:
        mass.append(rays.votes[k][active].gather(1,cls[:,None]).squeeze(1))
    p = torch.stack(mass,1)
    moments = torch.cat([p[:,:,None],p[:,:,None]*delta[:,None,:]],2)
    total = p.new_zeros((len(labels),len(EVIDENCE),3)).index_add_(0,focus,moments)
    return total[:,:,1:]/total[:,:,:1].clamp_min(1.e-20)


def anchors(rays,parts):
    device = rays.local.device
    ids = np.rint(parts.xy/base.fast.pair.CELL+99.5).astype('i8')
    cells = ids[:,0]*200+ids[:,1]
    labels = np.full(40000,-1,dtype='i8')
    labels[cells] = base.fast.pair.ACTORS[parts.label[parts.elements]]
    bias = offset(rays,torch.from_numpy(labels).to(device))
    change = bias[torch.from_numpy(cells).to(device)].double().cpu().numpy()
    result = np.zeros((len(parts.size),len(EVIDENCE),2))
    np.add.at(result,parts.elements,change*parts.share[:,None,None])
    if np.max(np.abs(result),initial=0.)>.20001 or not np.isfinite(result).all():
        raise ValueError('Invalid weighted center')
    return result


def align(current,previous,velocity,idx,rotation,gap):
    if (len(current)!=len(idx) or (idx<-1).any() or (idx>=len(previous)).any()
            or previous.shape!=velocity.shape or not .1<gap<2.):
        raise ValueError('Invalid actor correspondence')
    def old(x):
        return np.concatenate([x,np.zeros((1,*x.shape[1:]))])[idx]@rotation.T
    now = np.where((idx>=0)[:,None,None],(current-old(previous))/gap,0.)
    paired = np.where((idx>=0)[:,None,None],.5*(now+old(velocity)),0.)
    return now,paired


class History(base.History):
    def __init__(self):
        super().__init__()
        self.offset = self.velocity = None
        self.trace = []

    def step(self,packet,prev2cur,gaps,rays):
        record = super().step(packet,prev2cur,gaps)
        bias = anchors(rays,self.prior)
        if self.edge is None:
            self.offset,self.velocity = bias,np.zeros_like(bias)
            return None
        rotation = base.fast.fc.planar(prev2cur[1])[:2,:2]
        now,paired = align(bias,self.offset,self.velocity,self.edge[1],rotation,float(gaps[1]))
        self.offset,self.velocity = bias,now
        if record is None:
            return None
        v = record.choices['refit']
        choices = dict(refit=v,**{k:v+paired[:,i] for i,k in enumerate(EVIDENCE)})
        choices['difference'] = v+(paired[:,1]-paired[:,0])
        choices['reverse'] = v-paired[:,1]
        if tuple(choices)!=MODES:
            raise RuntimeError('Inconsistent arm names')
        selected = np.unique(record.a)
        self.trace = np.concatenate([np.linalg.norm(bias[selected],axis=-1),
                                     np.linalg.norm(paired[selected],axis=-1)],1).tolist()
        return record._replace(choices=choices)
