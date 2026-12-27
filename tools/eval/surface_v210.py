"""Motion, revealing the source and occluding the destination in one simplex.

Inputs are the same two camera posteriors and one measured odometry step.
No surface labels, instance identities, future pose, or visibility masks.
"""
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import evaluate_v202 as earlier

flow = earlier.flow
FORECAST = earlier.m.fp.tr.fc
SURFACE = (11,12,13,14,17)
BACKGROUND = tuple(j for j in range(18) if j!=4)
SERIES = ('frozen','source_all','target_all','both_all','source_surface','target_surface',
    'both_surface','history_source','history_both','span_equal','span','span_context',
    'cover_equal','cover','cover_reverse','cover_unsigned')


class Transport(NamedTuple):
    index: torch.Tensor
    ids: torch.Tensor
    before: torch.Tensor
    delta: torch.Tensor
    debit: float
    incoming: float
    overlap: int


def ground_type(labels):
    return (labels>=11)&(labels<=14)


def context_maps(pose):
    """The other observation at this world location, not along vehicle motion."""
    if pose.shape!=(3,3) or not np.isfinite(pose).all():
        raise ValueError('Invalid previous-to-current pose')
    ids = np.arange(40000,dtype=np.int32).reshape(200,200)
    return tuple(torch.from_numpy(FORECAST.warp(ids,t,fill=-1).reshape(-1)).long()
                 for t in (pose,np.linalg.inv(pose)))


def candidates(volume,reference,cover):
    """The whole vertical span, with the identical column and trajectory set."""
    src,plus,minus = reference[:3]
    base = volume.reshape(-1,16,18)
    q = base[src]
    dominant = q.argmax(-1)==4
    if not dominant.any(1).all():
        raise ValueError('Missing source footprint')
    z = torch.arange(16)[None]
    bottom = torch.where(dominant,z,16).amin(1)-1
    top = torch.where(dominant,z,-1).amax(1)+1
    initial = q[...,4]*((z>=bottom[:,None])&(z<=top[:,None]))
    index = torch.full((40000,),-1,dtype=torch.long)
    index[src] = torch.arange(len(src))
    def space(x):
        room = base[x,:,17]
        if cover:
            room = room+base[x,:,11:15].sum(-1)
        return room
    amount,it = flow.capacity(initial,tuple(space(x) for x in (plus,minus)),
                              tuple(index[x] for x in (plus,minus)))
    if (amount<reference.amount-1.e-6).any():
        raise ValueError('Changing the available height or room reduced capacity')
    return reference._replace(amount=amount,iterations=it)


def equal(reference,expanded):
    """Preserve the same total amount for each actor in each frame."""
    if reference.groups!=expanded.groups or not torch.equal(reference.group,expanded.group):
        raise ValueError('Mismatched vehicle identities')
    x,y = flow.budget(reference),flow.budget(expanded)
    scale = torch.where(y>0.,x/y.clamp_min(1.e-20),torch.zeros_like(y)).clamp(0.,1.)
    reduced = flow.scaled(expanded,scale)
    if not torch.allclose(flow.budget(reduced),x,rtol=1.e-5,atol=1.e-5):
        raise ValueError('Different per-actor amount')
    return reduced


def ledger(volume,packet,direction='forward'):
    """A positive change covers background, a negative change reveals it."""
    src,plus,minus,_,amount = packet[:5]
    if direction not in ('forward','reverse','unsigned'):
        raise ValueError('Unknown movement direction')
    dest = {'forward':(plus,),'reverse':(minus,),'unsigned':(plus,minus)}[direction]
    ids = torch.unique(torch.cat((src,*dest)))
    index = torch.full((40001,),-1,dtype=torch.long)
    index[ids] = torch.arange(len(ids))
    before = volume.reshape(-1,16,18)[ids]
    outgoing = before.new_zeros(len(ids),16)
    outgoing[index[src]] = amount
    incoming = torch.zeros_like(outgoing)
    for q in dest:
        incoming.index_add_(0,index[q],amount/len(dest))
    delta = incoming-outgoing
    a,b = outgoing.sum(),incoming.sum()
    if (not torch.isclose(a,b,atol=1.e-5,rtol=1.e-5) or
        ((before[...,4]+delta)< -1.e-6).any() or
        ((before[...,4]+delta)>1.+1.e-6).any()):
        raise ValueError('Car mass or probability violation')
    return Transport(index,ids,before,delta,float(a),float(b),int(((outgoing>0)&(incoming>0)).sum()))


def condition(q):
    """The last member of either allowed class set is the empty class."""
    denominator = q.sum(-1,keepdim=True)
    valid = denominator>1.e-12
    weight = torch.where(valid,q/denominator.clamp_min(1.e-12),torch.zeros_like(q))
    weight[...,-1] += (~valid[...,0]).float()
    return weight


def compose(move,mode='empty',other=None):
    """Only change the competition for noncar probability.

    At fixed net movement the car channel is equal bit for bit. If the
    background is locally absent and no history is provided, use free.
    """
    if mode not in ('empty','source_all','target_all','both_all',
                    'source_surface','target_surface','both_surface','history_source','history_both'):
        raise ValueError('Unknown background model')
    q,delta = move.before,move.delta
    result = q.clone()
    result[...,4] += delta
    result[...,17] -= delta
    if mode!='empty':
        allowed = BACKGROUND if mode.endswith('_all') else SURFACE
        x = q[...,list(allowed)]
        weight = condition(x)
        if mode.startswith('history'):
            if other is None or other.shape!=x.shape:
                raise ValueError('Need the other observation at the identical static world site')
            # Only net release can borrow evidence. The destination may
            # give up its own probability, never another frame's mass.
            weight = torch.where((delta<0)[...,None],condition(x+other),weight)
        source = mode.startswith(('source','both','history'))
        target = mode.startswith(('target','both')) or mode=='history_both'
        use = ((delta<0)&source)|((delta>0)&target)
        changed = x-delta[...,None]*weight
        result[...,list(allowed)] = torch.where(use[...,None],changed,result[...,list(allowed)])
    if (not torch.isfinite(result).all() or (result< -1.e-6).any() or
        ((result.sum(-1)-1.).abs()>1.e-5).any()):
        raise ValueError('Background exhausted its own capacity')
    return move.index,result.clamp_min_(0.),dict(debit=move.debit,delivered=move.incoming,
                                              overlap=move.overlap,outside=0.)


def observed(other,warp,ids):
    pos = warp[ids]
    x = other.reshape(-1,16,18)[pos.clamp_min(0)]
    return x[...,list(SURFACE)]*(pos>=0)[:,None,None]


def actions(volume,other,view,warp,k):
    original = flow.plan(volume,view,k,True)
    span = candidates(volume,original,False)
    cover = candidates(volume,span,True)
    frozen = ledger(volume,original)
    baseline = compose(frozen)
    old = flow.patch(volume,original,'forward')
    if not torch.equal(baseline[0],old[0]) or not torch.equal(baseline[1],old[1]):
        raise ValueError('Reconstructed action differs from v202')
    result = {'frozen':baseline}
    history = observed(other,warp,frozen.ids)
    for method in SERIES[1:9]:
        patch = compose(frozen,method,history)
        if not torch.equal(patch[1][...,4],baseline[1][...,4]):
            raise ValueError('Changed moving class between background controls')
        result[method] = patch
    expanded = ledger(volume,span)
    result['span_equal'] = compose(ledger(volume,equal(original,span)))
    result['span'] = compose(expanded)
    result['span_context'] = compose(expanded,'history_both',history)
    result['cover_equal'] = compose(ledger(volume,equal(original,cover)),'history_both',history)
    for mode,direction in (('cover','forward'),('cover_reverse','reverse'),('cover_unsigned','unsigned')):
        motion = ledger(volume,cover,direction)
        adjacent = observed(other,warp,motion.ids)
        result[mode] = compose(motion,'history_both',adjacent)
    if tuple(result)!=SERIES:
        raise ValueError('Unexpected background control')
    spent = {name:value[2]['debit'] for name,value in result.items()}
    for method in ('span_equal','cover_equal'):
        if not np.isclose(spent[method],spent['frozen'],rtol=1.e-5,atol=1.e-5):
            raise ValueError('Budget mismatch')
    for method in ('cover_reverse','cover_unsigned'):
        if not np.isclose(spent[method],spent['cover'],rtol=1.e-5,atol=1.e-5):
            raise ValueError('Direction mismatch')
    return result
