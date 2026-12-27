"""Camera-posterior correspondence with evidence against the static world.

Coordinates X,Y are model grid axes in metres. No annotation, frame id,
camera id, future pose or learned location table can enter this module.
"""
from typing import NamedTuple
import math
import torch
from torch.nn import functional as F


class Frame(NamedTuple):
    height: torch.Tensor
    classes: torch.Tensor
    semantic: torch.Tensor
    rgb: torch.Tensor


class Sites(NamedTuple):
    patch: torch.Tensor
    height: torch.Tensor
    classes: torch.Tensor
    semantic: torch.Tensor
    wrong: torch.Tensor
    rgb: torch.Tensor
    mass: torch.Tensor


class Match(NamedTuple):
    flow: torch.Tensor
    evidence: torch.Tensor


STEP = .8
SIDE = 100
ACTORS = (2,3,4,5,6,7,9,10)
ARMS = ('overlap','gain','change','joint','semantic','roll','rgb','both')


def avg(t):
    if t.shape[:2]!=(200,200):
        raise ValueError('Unexpected BEV shape')
    return t.float().reshape(100,2,100,2,-1).mean((1,3))


def frame(packet):
    height = avg(packet['body'])
    category = avg(packet['peak'][...,list(ACTORS)])
    return Frame(height,category,packet['semantic'].float(),packet['image'].float())


def register(old,pose):
    """Rigidly sample the previous frame on the present grid."""
    v = torch.cat(old,-1)
    t = torch.as_tensor(pose,device=v.device,dtype=v.dtype)
    if t.shape!=(3,3) or v.shape[:2]!=(SIDE,SIDE) or not torch.isfinite(t).all():
        raise ValueError('Expected a finite planar odometry increment')
    eye = torch.eye(3,device=t.device,dtype=t.dtype)
    if not torch.allclose(t[:2,:2].T@t[:2,:2],eye[:2,:2],atol=1.e-5) or (
            torch.det(t[:2,:2])<=0. or not torch.allclose(t[2],eye[2])):
        raise ValueError('Improper rigid transform')
    if torch.equal(t,eye):
        return old
    axis = torch.arange(SIDE,device=v.device,dtype=v.dtype)+.5-SIDE/2.
    xy = torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1)
    old_xy = (xy-t[:2,2]/STEP)@t[:2,:2]
    grid = old_xy.flip(-1)*(2./SIDE)
    p = F.grid_sample(v.permute(2,0,1)[None],grid[None],mode='bilinear',
                      padding_mode='zeros',align_corners=False)[0].permute(1,2,0)
    return Frame(*p.split([a.size(-1) for a in old],dim=2))


def unit(x):
    return F.normalize(x.flatten(0,1),dim=-1,eps=1.e-7)


def describe(f):
    mass = f.height.sum(-1)
    patch = F.unfold(mass[None,None],7,padding=3)[0].T.contiguous()
    s = unit(f.semantic.sqrt())
    return Sites(patch,unit(f.height.sqrt()),unit(f.classes.sqrt()),s,
                 s.reshape(SIDE,SIDE,-1).roll(SIDE//2,1).flatten(0,1),unit(f.rgb),mass.flatten())


def edges(a,b,dt):
    """Compact candidate graph. Allow low-confidence foreground at both ends."""
    if not .1<dt<1.:
        raise ValueError('Invalid adjacent capture gap')
    here = (a.height.amax(2)>1./18.).nonzero()
    then = (b.height.amax(2)>1./18.).flatten()
    radius = 15.6*float(dt)/STEP
    r = int(math.ceil(radius))
    d = torch.arange(-r,r+1,device=here.device)
    delta = torch.stack(torch.meshgrid(d,d,indexing='ij'),-1)
    delta = delta[(delta.square().sum(2)<=radius**2)&delta.ne(0).any(2)]
    pairs = here[:,None]-delta[None]
    within = ((pairs>=0)&(pairs<SIDE)).all(2)
    ix = pairs[:,:,0]*SIDE+pairs[:,:,1]
    row,col = torch.where(within&then[ix.clamp(0,SIDE*SIDE-1)])
    i = (here[:,0]*SIDE+here[:,1])[row]
    return i,ix[row,col],delta[col].float(),radius


def dot(p,q,i,j):
    if i is None:
        return (p*q).sum(1)
    return (p[i]*q[j]).sum(1)


def affinity(a,b,i=None,j=None):
    aa = a.patch.square().sum(1)
    bb = b.patch.square().sum(1)
    denom = aa+bb if i is None else aa[i]+bb[j]
    overlap = (2.*dot(a.patch,b.patch,i,j)/denom.clamp_min(1.e-12)).clamp(0.,1.)
    for t,u in ((a.height,b.height),(a.classes,b.classes)):
        overlap = overlap*dot(t,u,i,j).clamp(0.,1.)
    def compare(p,q):
        # Missing appearance is neutral. No spatial priors for blind cells.
        valid = p.square().sum(1)>0.
        ok = q.square().sum(1)>0.
        both = valid&ok if i is None else valid[i]&ok[j]
        return torch.where(both,dot(p,q,i,j).clamp(-1.,1.),1.)
    return overlap,compare(a.semantic,b.semantic),compare(a.wrong,b.wrong),.5*(1.+compare(a.rgb,b.rgb))


def assign(i,j,delta,score,size=SIDE):
    """One winner per site, penalizing candidates claimed more strongly elsewhere."""
    line = score.new_zeros(size*size)
    col = line.scatter_reduce(0,j,score,reduce='amax',include_self=True)
    prob = score.square()/col[j].clamp_min(1.e-12)
    best = line.scatter_reduce(0,i,prob,reduce='amax',include_self=True)
    num = len(i)
    seq = torch.arange(num,device=i.device)
    idx = i.new_full((size*size,),num)
    idx.scatter_reduce_(0,i,torch.where(prob==best[i],seq,num),reduce='amin',include_self=True)
    ids = torch.where(best>0.,idx,num)
    flow = torch.cat((delta,delta.new_zeros(1,2)),0)[ids]
    return Match(flow.reshape(size,size,2),best.reshape(size,size))


def average(t,k):
    return F.avg_pool2d(t.permute(2,0,1)[None],k,stride=1,padding=k//2)[0].permute(1,2,0)


def smooth(match,mass,k=5):
    """Consensus inside the observed foreground. A zero-evidence site can abstain."""
    w = mass[:,:,None]*match.evidence[:,:,None]
    m = average(torch.cat([match.flow*w,w],-1),k)
    den = m[:,:,2:]
    return Match(m[:,:,:2]/den.clamp_min(1.e-12),den[:,:,0]/average(mass[:,:,None],k)[:,:,0].clamp_min(1.e-12))


def solve(now,previous,pose,dt,arms=ARMS):
    """Estimate velocities in current ego axes, in metres per second."""
    if not set(arms)<=set(ARMS):
        raise ValueError('Unknown matching condition')
    old = register(previous,pose)
    i,j,delta,r = edges(now,old,dt)
    a,b = describe(now),describe(old)
    match,sem,wrong,rgb = affinity(a,b,i,j)
    still,s0,w0,r0 = affinity(a,b)
    new = ((a.mass-b.mass).clamp_min(0.)/a.mass.clamp_min(1.e-8))[i]
    lost = ((b.mass-a.mass).clamp_min(0.)/b.mass.clamp_min(1.e-8))[j]
    change = (new*lost).sqrt()
    penalty = 1./(1.+delta.square().sum(1)/(r*r))
    result = {}
    for arm in arms:
        score = match
        zero = still
        if arm in ('semantic','both'):
            score,zero = score*sem,zero*s0
        if arm=='roll':
            score,zero = score*wrong,zero*w0
        if arm in ('rgb','both'):
            score,zero = score*rgb,zero*r0
        if arm=='overlap':
            score = torch.where(score*penalty>zero[i],score,0.)
        elif arm!='change':
            score = (score-torch.maximum(zero[i],zero[j])).clamp_min(0.)
        if arm not in ('overlap','gain'):
            score = score*change
        motion = assign(i,j,delta*(STEP/dt),score*penalty)
        result[arm] = motion
        result[arm+'_smooth'] = smooth(motion,a.mass.view(SIDE,SIDE))
    return result
