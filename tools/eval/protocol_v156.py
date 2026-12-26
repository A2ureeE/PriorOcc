"""Fixed-size, without-replacement supervision at every forecast horizon.

Stratify on visible training labels only. Protect rare classes at the
sampling stage, then restore their population mass in both losses.
"""
import torch

from tools.eval import train_camera_mini as train


ARMS = dict(cover=3)
SOURCES = (train.fp,)


def quotas(population, samples):
    """One slot per present class, then capped square-root allocation.

    A sorted prefix can be taken in full. The largest residual budget per
    unsaturated root-weight is attained when all smaller capacities bind.
    Round cumulative counts to keep each row's total exactly fixed.
    """
    n = population
    if (n.ndim != 2 or n.dtype != torch.long or samples < 1 or
            ((n < 0).any() | (n.sum(1) < samples).any() | ((n > 0).sum(1) > samples).any())):
        raise ValueError('Expected counts and enough queries for every visible class')
    first = (n > 0).long()
    avail = n-first
    ordered = avail.sort(dim=1).values.double()
    weights = ordered.sqrt()
    used = ordered.cumsum(1)-ordered
    remaining = weights.flip(1).cumsum(1).flip(1)
    budget = samples-first.sum(1,keepdim=True)
    rates = (budget-used)/remaining.clamp_min(1.)
    scale = rates.amax(1,keepdim=True).clamp_min(0.)
    ideal = torch.minimum(avail.double(),scale*avail.double().sqrt())
    edges = ideal.cumsum(1).round().long()
    return first + edges - torch.cat((torch.zeros_like(edges[:,:1]),edges[:,:-1]),1)


@torch.no_grad()
def draw(gt, mask, samples, *, generator=None):
    """Uniform random ordering within each class. Ignore invisible and void."""
    if gt.shape != mask.shape or gt.ndim < 3 or gt.dtype != torch.uint8 or mask.dtype != torch.bool:
        raise ValueError('Expected aligned B,T and spatial axes')
    n,t = gt.shape[:2]
    target = gt.reshape(n*t,-1)
    valid = mask.reshape(n*t,-1) & (target < 18)
    # Use an actual random permutation, including for classes with few voxels.
    # Stable grouping after shuffling keeps the ordering within a class random.
    rows = [v.nonzero().flatten() for v in valid]
    if min(map(len,rows)) < samples:
        raise ValueError('Not enough visible cells')
    lookup, masses = [], []
    for labels,ids in zip(target,rows):
        shuffled = ids[torch.randperm(len(ids),device=gt.device,generator=generator)]
        values, order = labels[shuffled].sort(stable=True)
        boundaries = torch.arange(19,device=gt.device,dtype=gt.dtype)
        ends = torch.searchsorted(values,boundaries)
        lookup.append((shuffled,order,ends[:-1]))
        masses.append(ends[1:]-ends[:-1])
    counts = torch.stack(masses)
    selected = quotas(counts,samples)
    edges = selected.cumsum(1)
    pos = torch.arange(samples,device=gt.device).expand(len(edges),-1).contiguous()
    classes = torch.searchsorted(edges,pos,right=True)
    starts = torch.stack([p[2] for p in lookup])
    rank = pos + (starts-edges+selected).gather(1,classes)
    indices = torch.stack([seq[idx[r]] for (seq,idx,_),r in zip(lookup,rank)])
    # Use population units for TP and union, since the original objective
    # clamps the denominator at one voxel. Ratios need not be unbiased.
    weights = counts.double()/selected.clamp_min(1)
    importance = weights.gather(1,classes).float()
    return indices.view(n,t,samples),importance.view(n,t,samples)


def semantic_loss(p,y,w,ce=None):
    hit = p.gather(1,y[:,None]).flatten()
    tp = p.new_zeros(18).scatter_add_(0,y,hit*w)
    gt = p.new_zeros(18).scatter_add_(0,y,w)
    union = gt + (p*w[:,None]).sum(0) - tp
    present = gt[:-1]>0
    log_iou = tp[:-1].clamp_min(1.e-8).log()-union[:-1].clamp_min(1.).log()
    ce = w/w.mean() if ce is None else ce
    return -(hit.clamp_min(1.e-8).log()*ce).mean()-(log_iou*present).sum()/present.sum().clamp_min(1)


def occupied_loss(dual,flux,y,w,ce=None):
    winner = flux.detach()[:,:17].argmax(1)
    peak = dual[:,:17].amax(1)
    total = peak+dual[:,17]
    gate = torch.where(total>0,peak/total.clamp_min(1.e-12),torch.ones_like(total))
    correct = torch.where(y==17,1.-gate,gate)
    gt = gate.new_zeros(18).scatter_add_(0,y,w)[:17]
    tp = gate.new_zeros(17).scatter_add_(0,winner,gate*(winner==y)*w)
    fp = gate.new_zeros(17).scatter_add_(0,winner,gate*(winner!=y)*w)
    present = gt>0
    log_iou = tp.clamp_min(1.e-8).log()-(gt+fp).clamp_min(1.).log()
    ce = w/w.mean() if ce is None else ce
    return -(correct.clamp_min(1.e-8).log()*ce).mean()-(present*log_iou).sum()/present.sum().clamp_min(1)


def temporal(head,votes,labels,weights):
    labels = labels.transpose(0,1).reshape(len(votes),-1)
    # Preserve equal frame weights for the likelihood. Pool soft IoU in
    # visible voxel units, as in the reported per-step confusion matrices.
    ce = (weights/weights.mean(2,keepdim=True)).transpose(0,1).reshape(len(votes),-1)
    weights = weights.transpose(0,1).reshape(len(votes),-1)
    terms = []
    for k, x in enumerate(votes):
        paths = torch.cat([x,x[:,:2]],1)
        flux, dual = head(paths,k),head.occupancy(paths,k)
        y,w = labels[k],weights[k]
        terms.append(.5*(semantic_loss(flux,y,w,ce[k])+occupied_loss(dual,flux,y,w,ce[k])))
    return torch.stack(terms).mean()


class Student(train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Unknown temporal sampling mode')
        self.temporal_objective = 'winner'

    def _temporal_loss(self,y,previous,maps,t):
        ids,weights = draw(t.gt,t.mask,self.samples)
        votes = self._training_votes(y,previous,maps,ids,t)
        labels = t.gt.flatten(2).gather(2,ids).long()
        return temporal(self.head,votes,labels,weights)
