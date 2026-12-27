"""Train on three actual exposures per clip. All correspondence inputs are causal."""
import numpy as np
import torch
from torch.nn import functional as F

from tools.eval import allocation_v285 as transport, arrival_v293 as transfer
from tools.eval import columns_v284 as columns, compact_v293 as objects, halo_v305 as halo
from tools.eval import ego_motion as ego, memory_v307 as state, route_v285 as route
from tools.eval import terminal_v299 as sparse
from .sequence import NATIVE


def encode(net,inputs,k):
    frames = (x[:,k].cuda(non_blocking=True) for x in inputs[:3])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(*frames)


def registered(motion,gaps):
    if gaps[0]>0.:
        return ego.extrapolate(motion,gaps,'acceleration')
    return motion[-1]


class Track:
    def __init__(self):
        self.regions = objects.History()
        self.packet = None

    @torch.no_grad()
    def step(self,raw,motion,gaps,coeff):
        now = columns.compact(raw.float().softmax(-1).half().contiguous()).cpu().numpy()
        links = self.regions.step(now,motion,gaps)
        past,self.packet = self.packet,now
        if links is None:
            if gaps[0]>0.:
                raise ValueError('History missing despite paired motion')
            return None
        return halo.select(links,now,past,float(gaps[-1]),coeff)


@torch.no_grad()
def history(net,inputs,tracks,coeff):
    """The two early frames are local to this clip, with no history graph retained."""
    ids = torch.arange(NATIVE,device=net.motion.device)
    memory = [None]*len(tracks)
    for k in (0,1):
        logits,cues = encode(net,inputs,k)
        for b,track in enumerate(tracks):
            motion,gaps = inputs.motion[b,k].numpy(),inputs.gaps[b,k].numpy()
            if track.step(logits[b],motion,gaps,coeff) is not None:
                raise ValueError('Warm track in a freshly initialized clip')
            p = net.observation.select(logits[b],cues[b].half(),ids).view(200,200,16,18).half().contiguous()
            if k:
                table = route.trajectory(registered(motion,gaps),200,200,p.device)
                p = state.update(p,memory[b],F.pad(cues[b].half(),(0,3)),table[0,1],None)
            memory[b] = p
        del logits,cues
    return memory


def window(points,labels,table,links):
    step,site = np.divmod(points.numpy(),NATIVE)
    draw = step,site,labels.numpy()
    plans = [transport.prepare(track,'split',bool(i)) for i,track in enumerate(links)]
    query = sparse.gather(draw,table.cpu().numpy(),plans)
    cpu = sparse.compile_window(query,plans)
    return sparse.Window(*(v.to(table.device,non_blocking=True) for v in cpu))


@torch.no_grad()
def verify(net,raw,hint,memory,table,links,points,sem,occ):
    ids = torch.arange(NATIVE,device=table.device)
    now = net.observation.select(raw,hint,ids).reshape(200,200,16,18).half().contiguous()
    new = transfer.transfer(now,links[0])
    past = transfer.transfer(memory,links[1],True)
    dense = route.predict(memory,now,table,net.clock.tables(),new,past)
    expected = dense.flatten().index_select(0,points.cuda())
    diff = int((sparse.law.decide(sem,occ)!=expected).sum())
    if diff>2:
        raise ValueError(f'Sampled and dense temporal decisions differ at {diff} points')
    return diff


def objective(net,clip,check=False):
    n = len(clip.index)
    tracks = [Track() for _ in range(n)]
    coeff = net.motion.detach().cpu().numpy()
    inputs = clip.inputs
    memory = history(net,inputs,tracks,coeff)
    raw,hint = encode(net,inputs,2)
    results,checks = [],[]
    for b,track in enumerate(tracks):
        motion,gaps = inputs.motion[b,2].numpy(),inputs.gaps[b,2].numpy()
        if gaps[0]<=0:
            raise ValueError('Training requires three consecutive captures')
        links = track.step(raw[b],motion,gaps,coeff)
        table = route.trajectory(registered(motion,gaps),200,200,raw.device)
        ids = clip.points[b]
        q = window(ids,clip.labels[b],table,links)
        corrected = net.observation.select(raw[b],hint[b].half(),q.positions[0])
        previous = memory[b].view(-1,18).index_select(0,q.positions[1])
        choices = sparse.select(torch.stack((corrected.half(),previous)),q)
        moved = sparse.law.move(choices,q.r)
        sem,occ = net.clock(moved,q.time)
        if check:
            errors = verify(net,raw[b],hint[b].half(),memory[b],table,links,ids,sem,occ)
            checks.append(dict(index=int(clip.index[b]),errors=errors,sites=len(ids),
                               motion=[len(h.site) for h in links]))
        results.append((sem,occ,q.y))
    a,b,y = [torch.cat(v) for v in zip(*results)]
    count = y.bincount(minlength=18)
    weights = count.float().clamp_min(1).rsqrt()
    weights[-1] = 0.
    weights *= len(y)/(count*weights).sum().clamp_min(1.)
    occupancy,semantic = sparse.train_loss(a,b,y,weights)
    return occupancy,semantic,checks
