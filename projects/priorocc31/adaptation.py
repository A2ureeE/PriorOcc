"""Training-only samplers. Each arm exposes exactly the same number of sites."""
from typing import NamedTuple
import numpy as np
import torch

from . import learning as train, sampling, paired, sequence

MODES = ('uniform','category','conflict','paired')


class Samples(NamedTuple):
    index: int
    inputs: sequence.Frame
    points: torch.Tensor
    labels: torch.Tensor
    weight: torch.Tensor
    totals: torch.Tensor


def draws(read,frame,seed,mode):
    rng = np.random.default_rng(np.random.SeedSequence([299,seed,frame]))
    points,labels,weights = [],[],[]
    total = np.zeros(18,dtype=np.float64)
    for h,n in enumerate(sequence.DRAW):
        p = sampling.population(*read(frame+h))
        if mode=='paired':
            ix,w = paired.select(p,n,rng)
        else:
            ix,w = sampling.select(p,n,rng,mode)
        points.append(p.ids[ix]+h*sequence.NATIVE)
        labels.append(p.label[ix])
        weights.append(w)
        total += np.bincount(p.label,minlength=18)*(n/len(p.ids))
    y = np.concatenate(labels)
    w = np.concatenate(weights)
    if mode!='uniform':
        np.testing.assert_allclose(np.bincount(y,weights=w,minlength=18),total,atol=1.e-6)
    return tuple(torch.from_numpy(x) for x in (np.concatenate(points),y,w.astype('f'),total.astype('f')))


class Dataset(sequence.Clips):
    def __init__(self,data,seed,mode):
        super().__init__(data,seed)
        if mode not in MODES:
            raise ValueError('Unrecognized training policy')
        self.mode = mode

    def __getitem__(self,key):
        epoch,index = key
        if epoch<0 or not 0<=index<len(self):
            raise IndexError(key)
        ds = self.data
        j = ds.anchors[index]
        s = slice(j-2,j+1)
        d,t = sequence.history(ds.motion[s],ds.gaps[s])
        images = np.stack([ds.rgb(i) for i in range(j-2,j+1)])
        frame = sequence.Frame(*(torch.from_numpy(x) for x in (images,ds.k[s],ds.extrinsics[s],d,t)))
        return Samples(j,frame,*draws(ds.read,j,self.seed+epoch,self.mode))


def weights(totals):
    c = totals.float().sum(0).clamp_min(0.)
    w = c.clamp_min(1.).rsqrt()
    w[-1] = 0.
    return w*c.sum()/(c*w).sum().clamp_min(1.)


def loss(sem,occ,y,mass,totals):
    """Same two terms as terminal_v299, with known strata sizes and inverse weights."""
    foreground,free = occ[:,:17].amax(1),occ[:,17]
    occupied = torch.where(y==17,free,foreground)/(free+foreground).clamp_min(1.e-10)
    cls = train.sparse.law.normalize(sem).gather(1,y.clamp_max(16)[:,None]).squeeze(1)
    mask = -(mass*occupied.clamp_min(1.e-10).log()).mean()
    semantic = -(mass*weights(totals)[y]*cls.clamp_min(1.e-10).log()).mean()
    return mask,semantic


def entry(net,clip,check=False):
    """Yield both observations and every live donor path on selected endpoints."""
    batch = len(clip.index)
    tracks = [train.Track() for _ in range(batch)]
    coeff = net.motion.detach().cpu().numpy()
    inputs = clip.inputs
    memory = train.history(net,inputs,tracks,coeff)
    raw,hint = train.encode(net,inputs,2)
    for b,track in enumerate(tracks):
        motion,gaps = inputs.motion[b,2].numpy(),inputs.gaps[b,2].numpy()
        if gaps[0]<=0:
            raise ValueError('Training requires three consecutive captures')
        links = track.step(raw[b],motion,gaps,coeff)
        table = train.route.trajectory(train.registered(motion,gaps),200,200,raw.device)
        ids = clip.points[b]
        q = train.window(ids,clip.labels[b],table,links)
        current = net.observation.select(raw[b],hint[b].half(),q.positions[0])
        previous = memory[b].view(-1,18).index_select(0,q.positions[1])
        def verify(sem,occ):
            return train.verify(net,raw[b],hint[b].half(),memory[b],table,links,ids,sem,occ)
        yield current,previous,q,verify if check else None


def readout(net,current,previous,q):
    batch = train.sparse.select(torch.stack((current.half(),previous)),q)
    return net.clock(train.sparse.law.move(batch,q.r),q.time)


def objective(net,clip,check=False):
    rows,checks = [],[]
    for current,previous,q,verify in entry(net,clip,check):
        sem,occ = readout(net,current,previous,q)
        if verify is not None:
            checks.append(verify(sem,occ))
        rows.append((sem,occ,q.y))
    sem,occ,y = [torch.cat(v) for v in zip(*rows)]
    mass = clip.weight.flatten().to(y.device)
    totals = clip.totals.to(y.device)
    mask,cls = loss(sem,occ,y,mass,totals)
    return mask,cls,checks
