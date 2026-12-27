"""Backpropagate final decisions through two sparse moving world paths."""
from typing import NamedTuple
import numpy as np
import torch

MOBILE = (2,3,4,5,6,7,9,10)
DIMS = 22
# Inputs are the original motion, raw 3D observations, aligned 2D class
# support and a spatially shifted 2D control. No class-dependent weights.
ARMS = {'motion':list(range(4)),'spatial':list(range(10)),
        'semantic':list(range(16)),'wrong':[*range(10),*range(16,22)]}


def interpolate(field,xy):
    size = field.shape[0]
    if field.shape!=(size,size,8) or xy.shape!=(len(xy),2):
        raise ValueError('Need square actor support and XY coordinates')
    grid = (xy/80.+.5)*size-.5
    integer = np.floor(grid).astype('i8')
    step = np.array([[0,0],[0,1],[1,0],[1,1]])
    point = integer[:,None]+step
    scale = (1.-np.abs(grid[:,None]-point)).prod(-1)
    inside = ((point>=0)&(point<size)).all(-1)
    i,j = point.clip(0,size-1).transpose(2,0,1)
    return (field[i,j]*(scale*inside)[:,:,None]).sum(1)


def observation(packet,trace):
    if packet.shape!=(200,200,25) or trace.shape!=(80000,20):
        raise ValueError('Unpaired 3D and 2D support')
    raw = packet[:,:,1:9].astype('f')
    proj = trace.reshape(100,100,8,20)[:,:,:,MOBILE].astype('f')
    mass = np.square(proj).sum(2)
    q = np.sqrt(mass/(1.+mass.sum(2,keepdims=True)))
    return raw,q,np.roll(q,50,axis=0)


def design(track,a,b,pose,gap,past):
    """Probe the other observation at static and matched coordinates."""
    if pose.shape!=(3,3) or not .1<gap<2.:
        raise ValueError('Require observed SE(2) and a positive interval')
    site,offset,velocity,r = track
    origin = (np.stack((site//200,site%200),1)-99.5)*.4
    speed = np.linalg.norm(velocity,axis=1)*gap
    distance = speed/(.4+speed)
    R,t = pose[:2,:2],pose[:2,2]
    if past:
        fixed = origin@R.T+t
        shifted = (origin+offset)@R.T+t
    else:
        fixed = (origin-t)@R
        shifted = (origin-velocity*gap-t)@R
    label = a[0].reshape(-1,8)[site].astype('f8')
    label /= label.sum(1,keepdims=True).clip(min=1.e-12)
    x = [np.ones_like(r),2*r-1,distance,distance*(2*r-1)]
    for self_view,other in zip(a,b):
        center = interpolate(self_view,origin)
        still = interpolate(other,fixed)
        moving = interpolate(other,shifted)
        local,u,v = [(h*label).sum(1) for h in (center,still,moving)]
        contrast = v-u
        agreement = (center*(moving-still)).sum(1)
        x += [local,u,v,local*contrast,agreement,contrast*distance]
    return np.stack(x,1).astype('f')


def probabilities(r,x,w):
    """Log odds update with both deterministic endpoints preserved."""
    if w.shape!=(x.shape[-1],) or x.shape[:-1]!=r.shape:
        raise ValueError('One shared coefficient per input')
    scale = (x*w).sum(-1).clamp(-12.,12.).exp()
    return r*scale/((1.-r)+r*scale)


class Batch(NamedTuple):
    time: torch.Tensor   # horizon per selected output
    label: torch.Tensor
    votes: torch.Tensor  # (q,4,18) unmodified world and ego-relative observations
    leave: torch.Tensor  # (q,2) row of matched source or -1
    source: torch.Tensor # incoming edge -> row of matched source
    dest: torch.Tensor   # incoming edge -> query * 2 + world source
    offer: torch.Tensor  # (edge,8) actor evidence times bilinear weight
    r: torch.Tensor
    x: torch.Tensor


def normalize(x):
    return x/x.sum(-1,keepdim=True).clamp_min(1.e-15)


def move(data,ratio):
    """Use exactly the same release, capacity and restoration as v28.5."""
    p = normalize(data.votes.float())
    base = p[:,:2].reshape(-1,18)
    q = torch.cat((ratio,ratio.new_zeros(1)))[data.leave.reshape(-1)]
    mobile = torch.zeros(18,dtype=torch.bool,device=p.device)
    mobile[list(MOBILE)] = True
    take = mobile.float()[None]*base*q[:,None]
    background = base*(~mobile).float()[None]
    available = background.sum(-1,keepdim=True)
    room = available+take.sum(-1,keepdim=True)
    offered = data.offer.float()*ratio[data.source,None]
    received = base.new_zeros(len(base),8).index_add_(0,data.dest,offered)
    demand = received.sum(-1,keepdim=True)
    accepted = torch.minimum(room,demand)
    space = torch.zeros_like(base)
    space[:,MOBILE] = received*(accepted/demand.clamp_min(1.e-15))
    share = background/available.clamp_min(1.e-15)
    share[:,-1] += (available[:,0]==0.).float()
    result = torch.where(mobile[None],base-take+space,share*(room-accepted))
    return torch.cat((result.view(-1,2,18),p[:,2:]),1)


def scores(votes,times,config):
    """Continuous scores corresponding to route_v285, before the two argmaxes."""
    a,b,u,d = normalize(votes.float()).unbind(1)
    table,mode,base = config
    if mode!=2 or base is None:
        raise ValueError('Require the frozen two-decision head')
    c = table[times]
    r = base[times]
    delta = (a-b)*((a.sum(1)>0)&(b.sum(1)>0))[:,None]
    world = (a*c[:,:1]+b*c[:,1:2])*(c[:,4:22]*delta.abs()+c[:,58:76]*delta).exp()
    self_frame = (u*c[:,2:3]+d*c[:,3:4])*(c[:,22:40]*(u-d).abs()+c[:,76:]*(u-d)).exp()
    semantic = (world+self_frame)*c[:,40:58]
    all_votes = (a*r[:,:1]+b*r[:,1:2]+u*r[:,2:3]+d*r[:,3:4])*r[:,40:58]
    return semantic[:,:17],all_votes


def decide(semantic,joint):
    return torch.where(joint.argmax(-1)==17,17,semantic.argmax(-1))


def risk(semantic,joint,label,price):
    foreground = joint[:,:17].amax(1)
    free = joint[:,17]
    occupancy = torch.where(label==17,free,foreground)/(free+foreground).clamp_min(1.e-10)
    cls = normalize(semantic).gather(1,label.clamp_max(16)[:,None]).squeeze(1)
    loss = -(occupancy.clamp_min(1.e-10).log()+(label!=17)*cls.clamp_min(1.e-10).log())
    return (price[label]*loss).mean()
