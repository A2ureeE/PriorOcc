"""Same-instance entered/vacated ordering on top of v150 reflect.

Only the auxiliary loss uses the pair table. The student exports exactly
the ordinary fixed_flux state dict, with no inference-time accessor.
"""
import torch
from torch.nn import functional as F

from tools.eval import pair_targets_v165 as targets, protocol_v150 as views


ARMS = dict(paired=6,unpaired=6)
SOURCES = (targets,targets.audit,views,*views.SOURCES,views.train.fp)


def attach(data,pack):
    if data.split!='train' or data.foreground is not None:
        raise ValueError('Expected unmodified training windows without a teacher')
    bank,_ = targets.collect(data,pack)
    data.pair_bank = bank
    data.pair_sha256 = bank.sha256
    data.teacher_sha256 = None


def sparse_votes(current,previous,maps,sites):
    """Same four samples as bench_priorocc_window.selected_votes, with no padding."""
    b,nx,ny,nz,c = current.shape
    if previous.shape!=current.shape or maps.shape!=(b,5,3,nx*ny) or sites.shape[1]!=3 or c!=18:
        raise ValueError('Inconsistent training votes')
    batch,k,flat = sites.unbind(1)
    xy,z = flat//nz,flat%nz
    def read(y,slot):
        world = maps[batch,k,slot,xy]
        pair = torch.stack([world.clamp_min(0),xy],1)
        prob = y[batch[:,None],pair//ny,pair%ny,z[:,None]].float().softmax(-1)
        return prob[:,0]*(world>=0)[:,None],prob[:,1]
    a,c0 = read(current,0)
    b0,d = read(previous.detach(),1)
    return torch.stack([a,b0,c0,d],1)


def exchange(scores,plan):
    """Mean log odds per region. Each edge links a positive and a negative region."""
    if scores.ndim!=1 or len(scores)!=len(plan.sites):
        raise ValueError('One log odds value per position required')
    if not scores.numel():
        return scores.sum()
    sizes = plan.lengths.to(scores.device)
    means = torch.segment_reduce(scores,'mean',lengths=sizes)
    pos,neg = plan.edges.to(scores.device).unbind(1)
    loss = F.softplus(means[2*neg+1]-means[2*pos])
    return (loss*plan.weights.to(scores.device)).sum()


def unbiased_score(head,paths,k,labels):
    # Comparing the same class and horizon cancels the class and vacancy
    # intercepts. Drop the bias here explicitly to avoid roundoff gradients.
    pred = torch.func.functional_call(head,{'bias':torch.zeros_like(head.bias)},(paths,k))
    log = pred.gather(1,torch.stack([labels,torch.full_like(labels,17)],1))
    ratio = log.clamp_min(torch.finfo(log.dtype).tiny).log()
    return ratio[:,0]-ratio[:,1]


def loss(head,current,previous,maps,plan):
    if not len(plan.sites):
        return current.reshape(-1)[0]*0.
    sites = plan.sites.to(device=current.device)
    votes = sparse_votes(current,previous,maps,sites[:,:3])
    scores = []
    start = 0
    for k,n in enumerate(plan.chunks,1):
        if not n:
            continue
        x = votes[start:start+n]
        paths = torch.cat((x,x[:,:2]),1)
        labels = sites[start:start+n,3]
        scores.append(.5*(unbiased_score(head,paths,k,labels)+
                          unbiased_score(head.occupancy,paths,k,labels)))
        start += n
    return exchange(torch.cat(scores),plan)


class Student(views.Student):
    def configure(self,arm,seed):
        if arm not in ARMS or self.projector.split!='train':
            raise ValueError('Expected a motion supervision arm and a training projector')
        super().configure('reflect',seed)
        self.pairing = arm
        self._pair_tokens = self._aux = self.monitor = None

    def _losses(self,inputs,*args):
        if self._pair_tokens is not None or not self.training:
            raise ValueError('Expected a single training forward')
        self._pair_tokens = inputs.tokens
        try:
            out = super()._losses(inputs,*args)
            if self._aux is None:
                raise ValueError('Missing exchange loss')
            out['loss_exchange'] = self._aux
            return out
        finally:
            self._pair_tokens = self._aux = None

    def _temporal_loss(self,y,previous,maps,t):
        base = super()._temporal_loss(y,previous,maps,t)
        plan = self.projector.pair_bank.plan(self._pair_tokens,self.pairing)
        self._aux = loss(self.head,y,previous,maps,plan)
        if self.monitor is not None:
            self.monitor(self.head,y,previous,maps,plan,base,self._aux)
        return base
