"""Two aligned vehicle footprints and conservative posterior movement.

This module has no label, visibility or trajectory interface. Each frame
has its own world sampling grid, but both motions refer to the same pair
of matched image-derived shapes. Costs of a transport stay within the
per-voxel simplex and are shared between signed controls.
"""
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import shape_v174 as shape
from tools.eval import sparse_v174 as sparse


class View(NamedTuple):
    xy: torch.Tensor
    group: torch.Tensor
    velocity: torch.Tensor
    groups: int
    age: float


class Flow(NamedTuple):
    source: torch.Tensor
    plus: torch.Tensor
    minus: torch.Tensor
    group: torch.Tensor
    amount: torch.Tensor
    groups: int
    conflicts: int
    iterations: int


def footprint(x,xy):
    """Recreate only the image-selected geometric descriptors and centroids."""
    y = x[xy[:,0],xy[:,1]]
    frame = dict(xy=xy.numpy(),label=y.argmax(-1).numpy(),scores=y[:,:,[4,7]].half().numpy(),
                 camera=np.zeros((len(xy),1)))
    return shape.components(frame,4)


def matched(now,old,proposal,pose,dt):
    """Recover the exact old components behind the frozen velocity estimates.

    The proposal already resolved assignments using learned image vectors.
    Recover the prior component via its exact matched centre and verify
    uniqueness. No new matching cost is fitted or evaluated.
    """
    if (not .1<dt<1. or pose.shape!=(3,3) or not np.isfinite(pose).all() or
        not np.allclose(pose[:2,:2].T@pose[:2,:2],np.eye(2),atol=2.e-6)):
        raise ValueError('Expected a measured previous-to-current planar transform')
    current_xy = torch.as_tensor(proposal.xy,dtype=torch.long)
    prior_xy = sparse.selected(old)[1]
    current,prior = footprint(now,current_xy),footprint(old,prior_xy)
    if not np.array_equal(current.group,proposal.group):
        raise ValueError('Current component has changed')
    n = current.count
    mapping = np.full(prior.count,-1,np.int64)
    active = np.flatnonzero(proposal.permit)
    if len(active):
        if not prior.count:
            raise ValueError('No historical component')
        here = shape.profiles(current,np.eye(3))[0]
        then = shape.profiles(prior,pose)[0]
        expected = here[active]-proposal.velocity[active]*dt
        distance = np.linalg.norm(expected[:,None,:]-then[None,:,:],axis=2)
        keep = distance<1.e-6
        if not (keep.sum(1)==1).all() or (keep.sum(0)>1).any():
            raise ValueError('Not a unique old component for every accepted motion')
        mapping[keep.argmax(1)] = active
    v = np.where(proposal.permit[:,None],proposal.velocity,0.)
    now_group = np.where(proposal.permit[current.group],current.group,-1)
    # Rows are velocity vectors. Multiplying by R rotates them back to
    # previous-ego coordinates. A frame translation never affects velocity.
    past_v = v@pose[:2,:2]
    def view(xy,group,speed,age):
        return View(xy,torch.as_tensor(group,dtype=torch.long),torch.as_tensor(speed,dtype=torch.float32),n,age)
    return view(current_xy,now_group,v,0.),view(prior_xy,mapping[prior.group],past_v,float(dt))


def available(prob,extend):
    """Use dominant car levels, or a one-level extension of their envelope.

    The extension may move car probability when free is currently leading.
    It may not raid a winning ground posterior or a competing foreground.
    """
    label = prob.argmax(-1)
    core = label==4
    if not extend:
        return core
    z = torch.arange(prob.size(1))[None]
    bottom = torch.where(core,z,prob.size(1)+1).amin(1)
    top = torch.where(core,z,-2).amax(1)
    return ((z>=bottom[:,None]-1)&(z<=top[:,None]+1)&(prob[...,:17].argmax(-1)==4))


def capacity(amount,free,previous):
    """Monotone common capacity on each same-object translation chain.

    For every sign, the mass that arrives may consume initial free space
    plus a simultaneous departure at that height of the same object. A
    translated line cannot cross more than 200 grid cells. A new minimum
    can propagate from an endpoint by one source cell per iteration.
    """
    if any(len(x)!=len(amount) for x in (*free,*previous)):
        raise ValueError('Mismatched amount and capacity')
    for count in range(1,202):
        q = torch.cat((amount,amount.new_zeros((1,amount.shape[1]))))
        revised = torch.minimum(torch.minimum(amount,free[0]+q[previous[0]]),free[1]+q[previous[1]])
        if torch.equal(revised,amount):
            return amount,count
        amount = revised
    raise ValueError('Nonconverging translation budget')


def plan(volume,view,k,extend):
    if volume.shape!=(200,200,16,18) or k not in (1,2):
        raise ValueError('Unexpected grid or forecast')
    xy,group,velocity,n,age = view
    if (len(xy)!=len(group) or len(velocity)!=n or (group>=n).any() or
            not torch.isfinite(velocity).all() or not 0<=age<1):
        raise ValueError('Invalid component membership or velocity')
    active = group>=0
    selected = xy[active]
    owners = group[active]
    shift = torch.round(velocity*((.5*k+age)/.4)).long()[owners]
    def encode(q):
        return q[:,0]*200+q[:,1]
    destinations = selected+shift,selected-shift
    ok = shift.ne(0).any(1)
    for dst in destinations:
        ok &= ((dst>=0)&(dst<200)).all(1)
    # Other observed car columns are reserved, even if motion is rejected.
    owner = torch.full((40000,),-2,dtype=torch.long)
    owner[encode(xy)] = group
    selected,owners = selected[ok],owners[ok]
    src = encode(selected)
    targets = tuple(encode(t[ok]) for t in destinations)
    clean = torch.ones(len(src),dtype=torch.bool)
    for dst in targets:
        clean &= (owner[dst]==-2)|(owner[dst]==owners)
        clean &= torch.bincount(dst,minlength=40000)[dst]==1
    count = int((~clean).sum())
    src,owners = src[clean],owners[clean]
    plus,minus = (x[clean] for x in targets)
    # Occupied columns whose movement was rejected do not free capacity.
    index = torch.full((40000,),-1,dtype=torch.long)
    index[src] = torch.arange(len(src))
    base = volume.reshape(-1,16,18)
    q = base[src]
    initial = q[...,4]*available(q,extend)
    free = tuple(base[x,:,17] for x in (plus,minus))
    prior = tuple(index[x] for x in (plus,minus))
    amount,it = capacity(initial,free,prior)
    return Flow(src,plus,minus,owners,amount,n,count,it)


def budget(flow):
    return flow.amount.new_zeros(flow.groups).index_add_(0,flow.group,flow.amount.sum(1))


def scaled(flow,scale):
    if scale.shape!=(flow.groups,) or not ((scale>=0)&(scale<=1)).all():
        raise ValueError('Only reduce one whole component at a time')
    return flow._replace(amount=flow.amount*scale[flow.group,None])


def balance(a,b):
    """Keep total A-only expenditure while routing up to half through B."""
    x,y = budget(a),budget(b)
    if x.shape!=y.shape:
        raise ValueError('Unmatched object assignments')
    transfer = torch.minimum(.5*x,y)
    pa = scaled(a,1.-transfer/x.clamp_min(1.e-12))
    pb = scaled(b,(transfer/y.clamp_min(1.e-12)).clamp_max(1.))
    if not torch.allclose(budget(pa)+budget(pb),x,atol=1.e-5,rtol=1.e-5):
        raise ValueError('Unmatched two-frame amount')
    return pa,pb


def patch(volume,flow,direction):
    """Return the same sparse interface and accounting as the v174 edit."""
    if direction not in ('forward','reverse','unsigned'):
        raise ValueError('Unknown control')
    src,plus,minus,_,amt,_,_,_ = flow
    signs = {'forward':(plus,),'reverse':(minus,),'unsigned':(plus,minus)}[direction]
    ids = torch.unique(torch.cat((src,*signs)))
    index = torch.full((40001,),-1,dtype=torch.long)
    index[ids] = torch.arange(len(ids))
    result = volume.reshape(-1,16,18)[ids]
    debit = result.new_zeros(len(ids),16)
    debit[index[src]] = amt
    arrival = torch.zeros_like(debit)
    for dest in signs:
        arrival.index_add_(0,index[dest],amt/len(signs))
    net = arrival-debit
    result[...,4] += net
    result[...,17] -= net
    if ((result< -1.e-6).any() or not torch.isfinite(result).all()
        or ((result.sum(-1)-1.).abs()>1.e-5).any()
        or not torch.isclose(arrival.sum(),debit.sum(),atol=1.e-5,rtol=1.e-5)):
        raise ValueError('Invalid mass transport')
    return index,result.clamp_min_(0.),dict(debit=float(debit.sum()),delivered=float(arrival.sum()),
          net=float(.5*net.abs().sum()),columns=len(src),outside=0.)
