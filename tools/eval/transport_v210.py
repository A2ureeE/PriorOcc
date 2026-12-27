"""Two-frame vehicle motion and ground exposure from arbitrary Occ3D posteriors.

No model object, checkpoints, annotations, forecast head or data files. All
inputs are current or already observed. CPU inference only. Array convention
[X, Y, Z, class], 0.4 m cells. Positive X/Y displacements follow the grid.
"""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import map_coordinates
import torch

from tools.eval import shape_v174 as shape


CAR, EMPTY = 4, 17
LOCAL = (11, 12, 13, 14, EMPTY)
GRID = (200,200,16,18)


class Frame(NamedTuple):
    xy: torch.Tensor
    part: shape.Shape
    peak: np.ndarray


class Motion(NamedTuple):
    xy: torch.Tensor
    group: torch.Tensor
    velocity: torch.Tensor
    age: float


class Patch(NamedTuple):
    index: torch.Tensor
    values: torch.Tensor
    info: dict


def _require(x):
    if (not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32
            or tuple(x.shape)!=GRID):
        raise ValueError('Expected CPU float32 class probabilities [200,200,16,18]')


@torch.no_grad()
def encode(x,features=None):
    """Per-frame cache. A callable supplies descriptors at selected [N,2] xy.

    Features can also be a dense [200,200,C] array or a sparse [N,C] array
    in torch.nonzero order. Omit them for shape-only matching.
    """
    _require(x)
    peak = x[...,CAR].amax(2)
    if not torch.isfinite(peak).all() or peak.min()<0. or peak.max()>1.+1.e-6:
        raise ValueError('Invalid car posterior')
    q = (peak>=1./19).nonzero()
    values = x[q[:,0],q[:,1]]
    labels = values.argmax(-1)
    keep = (labels==CAR).any(1)
    xy = q[keep]
    if features is None:
        vectors = np.zeros((len(xy),1))
    else:
        vectors = features(xy) if callable(features) else features
        vectors = np.asarray(vectors)
        if vectors.ndim==3 and vectors.shape[:2]==GRID[:2]:
            vectors = vectors[tuple(xy.numpy().T)]
        if vectors.ndim!=2 or len(vectors)!=len(xy) or not np.isfinite(vectors).all():
            raise ValueError('Inconsistent image descriptors')
    scores = values[keep][:,:,[CAR,7]].half().numpy()
    part = shape.components(dict(xy=xy.numpy(),label=labels[keep].numpy(),scores=scores,
                              camera=vectors),CAR)
    return Frame(xy,part,peak.half().numpy())


def _positive_change(part,velocity,peak,prior,t,dt):
    """Require stronger support at both observed ends than at crossed ends."""
    origins = part.xy-dt*velocity[part.group]
    positions = np.stack((part.xy,origins),1).reshape(-1,2)
    def sample(prob,xy):
        return map_coordinates(prob.astype('f'),(xy/.4+99.5).T,order=1,
                   mode='constant',cval=np.nan,prefilter=False).reshape(-1,2).T
    here,there = sample(peak,positions)
    last,was = sample(prior,(positions-t[:2,2])@t[:2,:2])
    valid = np.isfinite(here+there+last+was)
    diff = np.stack((here-last,was-there,here-there,was-last),1)
    return (part.pool(np.where(valid[:,None],diff,0.))>0.).all(1)


def link(current,previous,prev_to_now,dt):
    """Use the same measured motion in both observed coordinate systems."""
    t = np.asarray(prev_to_now,dtype=float)
    if (t.shape!=(3,3) or not np.isfinite(t).all() or not .1<dt<1.
        or not np.allclose(t[2],[0.,0.,1.]) or np.linalg.det(t[:2,:2])<=0.
        or not np.allclose(t[:2,:2].T@t[:2,:2],np.eye(2),atol=2.e-6)):
        raise ValueError('Invalid measured previous-to-current planar pose or time gap')
    a,b = current.part,previous.part
    v = np.zeros((a.count,2))
    active = np.zeros(a.count,dtype=bool)
    mapping = np.full(b.count,-1,dtype=np.int64)
    if a.count and b.count:
        if a.image.shape[1]!=b.image.shape[1]:
            raise ValueError('Different descriptor widths')
        now = shape.profiles(a,np.eye(3))
        v = shape.match(a,b,now,t,dt)[0]
        active = np.any(v!=0.,axis=1)&_positive_change(a,v,current.peak,previous.peak,t,dt)
        expected = now[0]-v*dt
        centers = shape.profiles(b,t)[0]
        match = (np.linalg.norm(expected[:,None,:]-centers[None,:,:],axis=2)<1.e-6)&active[:,None]
        valid = match&(match.sum(0)==1)[None,:]&(match.sum(1)==1)[:,None]
        i,j = np.nonzero(valid)
        mapping[j] = i
        active = valid.any(1)
        v = np.where(active[:,None],v,0.)
    here = np.where(active[a.group],a.group,-1)
    prior = mapping[b.group]
    return (Motion(current.xy,torch.as_tensor(here,dtype=torch.long),torch.tensor(v,dtype=torch.float32),0.),
            Motion(previous.xy,torch.as_tensor(prior,dtype=torch.long),torch.tensor(v@t[:2,:2],dtype=torch.float32),float(dt)))


def _lookup(ids,other_to_local):
    """Map local xy centres into the other observation with nearest sampling."""
    inv = np.linalg.inv(other_to_local)
    x,y = ids.numpy()//200-99.5,ids.numpy()%200-99.5
    i,j = (np.floor(a*x+b*y+t/.4+100).astype(np.int64) for a,b,t in inv[:2])
    return torch.from_numpy(np.where((i>=0)&(i<200)&(j>=0)&(j<200),i*200+j,-1))


def _traffic(x,view,k):
    """Keep only non-conflicting destinations under both motion directions."""
    xy,group,speed,age = view
    mask = group>=0
    actors = group[mask]
    src = xy[mask]
    offset = torch.round(speed*((.5*k+age)/.4)).long()[actors]
    valid = offset.ne(0).any(1)
    ends = (src+offset,src-offset)
    for dst in ends:
        valid &= ((dst>=0)&(dst<200)).all(1)
    def encode_xy(q):
        return q[:,0]*200+q[:,1]
    owner = torch.full((40000,),-2,dtype=torch.long)
    owner[encode_xy(xy)] = group
    dest = tuple(encode_xy(ep[valid]) for ep in ends)
    keep = torch.ones(int(valid.sum()),dtype=torch.bool)
    for dst in dest:
        keep &= ((owner[dst]==-2)|(owner[dst]==actors[valid]))
        keep &= torch.bincount(dst,minlength=40000)[dst]==1
    src = encode_xy(src[valid])[keep]
    dst = tuple(d[keep] for d in dest)
    # Span one level beyond the first and last car-winning heights.
    volume = x.view(-1,16,18) if x.is_contiguous() else x.reshape(-1,16,18)
    levels = volume[src]
    win = levels.argmax(-1)==CAR
    if not win.any(1).all():
        raise ValueError('Source frame cache does not match its posterior')
    z = torch.arange(16)[None]
    lo = torch.where(win,z,16).amin(1)-1
    hi = torch.where(win,z,-1).amax(1)+1
    amount = levels[...,CAR]*((z>=lo[:,None])&(z<=hi[:,None]))
    space = [volume[d,:,EMPTY]+volume[d,:,11:15].sum(-1) for d in dst]
    index = torch.full((40000,),-1,dtype=torch.long)
    index[src] = torch.arange(len(src))
    prior = [index[d] for d in dst]
    for _ in range(201):
        q = torch.cat((amount,amount.new_zeros((1,16))))
        update = torch.minimum(torch.minimum(amount,space[0]+q[prior[0]]),space[1]+q[prior[1]])
        if torch.equal(amount,update):
            return src,dst,amount
        amount = update
    raise ValueError('Unresolved chain of overlapping vehicle columns')


def _distribution(x):
    d = x.sum(-1,keepdim=True)
    result = torch.where(d>1.e-12,x/d.clamp_min(1.e-12),torch.zeros_like(x))
    result[...,-1] += (d[...,0]<=1.e-12).float()
    return result


@torch.no_grad()
def move(x,other,view,other_to_local,k,*,direction='forward'):
    """Local-world patch for k=1 or 2. Both controls have identical car debit."""
    _require(x)
    _require(other)
    if direction not in ('forward','reverse','unsigned') or k not in (1,2):
        raise ValueError('Unknown direction or unsupported horizon')
    src,ends,amount = _traffic(x,view,k)
    outputs = {'forward':ends[:1],'reverse':ends[1:],'unsigned':ends}[direction]
    ids = torch.unique(torch.cat((src,*outputs)))
    index = torch.full((40001,),-1,dtype=torch.long)
    index[ids] = torch.arange(len(ids))
    before = x.reshape(-1,16,18)[ids]
    debit = x.new_zeros(len(ids),16)
    debit[index[src]] = amount
    credit = torch.zeros_like(debit)
    for dst in outputs:
        credit.index_add_(0,index[dst],amount/len(outputs))
    delta = credit-debit
    result = before.clone()
    result[...,CAR] += delta
    aligned = _lookup(ids,other_to_local)
    history = other.reshape(-1,16,18)[aligned.clamp_min(0)]
    background = before[...,list(LOCAL)]
    reference = history[...,list(LOCAL)]*(aligned>=0)[:,None,None]
    condition = _distribution(torch.where((delta<0)[...,None],background+reference,background))
    result[...,list(LOCAL)] = background-delta[...,None]*condition
    if (not torch.isfinite(result).all() or (result< -1.e-6).any() or
        ((result.sum(-1)-1.).abs()>1.e-5).any() or
        not torch.isclose(credit.sum(),debit.sum(),rtol=1.e-5,atol=1.e-5)):
        raise ValueError('Invalid posterior, exhausted capacity or inconsistent movement')
    return Patch(index,result.clamp_min_(0.),dict(debit=float(debit.sum()),delivered=float(credit.sum()),
                 overlap=int(((debit>0)&(credit>0)).sum()),outside=0.))


@torch.no_grad()
def forecast(now,old,prev_to_now,dt,*,current=None,previous=None,direction='forward'):
    """Return local-world replacements indexed by lead (1=0.5 s, 2=1 s).

    Output is {1:(A,B),2:(A,None)}. A modifies the current world route,
    B the previous world route. Warp to the forecast frame *after* patching.
    Other routes, current-time output and longer leads remain untouched.
    Missing history yields a no-op. Do not reuse caches across scene cuts.
    """
    _require(now)
    if old is None:
        return {1:(None,None),2:(None,None)}
    _require(old)
    current = encode(now) if current is None else current
    previous = encode(old) if previous is None else previous
    t = np.asarray(prev_to_now,dtype=float)
    a,b = link(current,previous,t,dt)
    pair = {}
    for k in (1,2):
        first = move(now,old,a,t,k,direction=direction)
        second = move(old,now,b,np.linalg.inv(t),k,direction=direction) if k==1 else None
        pair[k] = first,second
    return pair


def replace(x,patch):
    """Optional dense materialization, preserving the original input."""
    _require(x)
    if patch is None:
        return x
    result = x.contiguous().clone()
    idx = patch.index[:-1]
    active = idx>=0
    result.view(-1,16,18)[active] = patch.values[idx[active]]
    return result
