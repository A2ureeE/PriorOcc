"""From selected 3D and 4D outputs back to both frames' image features.

The geometry is prepared without a label input. Every selected output reads
all of its real donor sites. Values for unsampled columns do not enter loss.
"""
from typing import NamedTuple
import numpy as np
import torch
from tools.eval import sample_v297 as samples, channel_v299 as layer

law,x = samples.law,layer.x
N = 4096


class Window(NamedTuple):
    time: torch.Tensor
    y: torch.Tensor
    positions: torch.Tensor
    address: torch.Tensor
    leave: torch.Tensor
    destination: torch.Tensor
    source: torch.Tensor
    r: torch.Tensor
    amount: torch.Tensor


def sample(step,seed):
    """Half the supervision on the present, half shared by four future times."""
    ids = step.visible.numpy()
    rng = np.random.default_rng(np.random.SeedSequence([299,seed,step.index]))
    limits = ids.searchsorted(np.arange(6)*640000)
    if np.diff(limits).min()<N//2:
        raise ValueError('Need five visible volumes')
    choice = np.concatenate([rng.choice(b-a,N//(2 if k==0 else 8),False)+a
                             for k,(a,b) in enumerate(zip(limits,limits[1:]))])
    when,vox = np.divmod(ids[choice].astype('i8'),640000)
    code = step.truth[choice].astype('i8')//18
    np.testing.assert_array_equal(when,code//18)
    return when,vox,code%18


def gather(draw,maps,plans):
    when,v,y = draw
    column = maps[when,:2,v//16]
    rows = []
    for k,plan in enumerate(plans):
        time,pos = when-(1-k),column[:,k]
        values = plan.routes.lookup.numpy()[time.clip(min=0),pos.clip(min=0)]
        rows.append(np.where((time>=0)&(pos>=0),values,-1))
    return when,v,column,np.stack(rows,1),y


def compile_window(sel,plans):
    when,v,column,rows,y = sel
    positions,address,removed,source,destination,offered,r = ([] for _ in range(7))
    offset = 0
    for k,plan in enumerate(plans):
        route = plan.routes
        leave,src,to,weight = samples.incidence(route,rows[:,k])
        origin = route.source.numpy()[src]
        world = np.where(column[:,k]>=0,column[:,k]*16+v%16,-1)
        requested = np.r_[world,v,origin*16+v[to]%16]
        ids = np.unique(requested[requested>=0])
        # The -1 sentinel is global, independent of the number of rows sampled.
        rev = np.where(requested>=0,np.searchsorted(ids,requested),-1)
        positions.append(ids)
        address.append(rev)
        removed.append(np.where(leave<0,-1,offset+leave))
        destination.append(to*2+k)
        source.append(src+offset)
        r.append(plan.fraction.numpy())
        offset += len(route.source)
        offered.append(weight)
    n = max(map(len,positions))
    length = max(map(len,address))
    # A separate edge list avoids reading the padded address tail as a donation.
    pos = np.stack([np.pad(a,(0,n-len(a))) for a in positions])
    indices = np.stack([np.pad(a,(0,length-len(a)),constant_values=-1) for a in address])
    quantity = np.stack([np.pad(a,(0,length-len(address[j]))) for j,a in enumerate(offered)])
    edge = np.stack([np.pad(a,(0,length-len(address[j]))) for j,a in enumerate(destination)])
    src = np.stack([np.pad(a,(0,length-len(address[j]))) for j,a in enumerate(source)])
    return Window(*(torch.from_numpy(z) for z in (when,y,pos,indices,np.stack(removed,1),edge,src,
                                                   np.concatenate(r),quantity)))


def select(values,window):
    """From 2 x unique sites x 18 classes to the two moving and two local paths."""
    b = torch.arange(2,device=values.device)[:,None]
    n = len(window.y)
    at = window.address
    prob = law.normalize(values[b,at.clamp_min(0)].float())*(at>=0)[:,:,None]
    votes = torch.cat([prob[:,:n],prob[:,n:2*n]],0).transpose(0,1)
    offer = prob[:,2*n:,law.MOBILE]*window.amount[:,:,None]
    return law.Batch(window.time,window.y,votes,window.leave,window.source.flatten(),
                     window.destination.flatten(),offer.flatten(0,1),window.r,values.new_empty((0,0)))


def evaluate(net,grids,hints,window,head,amp=True):
    config,mod = head
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        logits = layer.geom.sparse_spatial(net,grids,window.positions)
    calibrated = mod(logits.float().softmax(-1),hints)
    packed = select(calibrated,window)
    moves = law.move(packed,window.r)
    return law.scores(moves,window.time,config),moves


def train_loss(cls,joint,y,weights):
    """Preserve the free threshold, balance the class competition within occupied sites."""
    foreground = joint[:,:17].amax(1)
    free = joint[:,17]
    occupancy = torch.where(y==17,free,foreground)/(free+foreground).clamp_min(1.e-10)
    prob = law.normalize(cls).gather(1,y.clamp_max(16)[:,None]).squeeze(1)
    mask = -occupancy.clamp_min(1.e-10).log().mean()
    sem = -(weights[y]*prob.clamp_min(1.e-10).log()).mean()
    return mask,sem
