"""Learn a relative score for each past trajectory vs staying still.

The score carries no class id, absolute velocity direction, location,
scene, camera, target identity, or future pose at inference.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('pair','geometry','context','rgb','presence','wrong','center','prior')
WIDTH = 28


@dataclass
class Examples:
    rows: list
    features: torch.Tensor
    mask: torch.Tensor
    displacement: torch.Tensor


def pack(packets,frames,fold,arm):
    """All candidates are in *metres per nominal half second*."""
    if arm not in ARMS or fold not in range(4) or not frames or len(set(frames))!=len(frames):
        raise ValueError('Unexpected model or collection')
    rows,features,actions,owners = [],[],[],[]
    for j in frames:
        v = packets[j]
        n = len(v['kind'])
        use = np.ones(len(v['ids']),bool)
        if arm=='pair':
            # Direct preceding frame only. Two-frame gaps exceed 0.75 s in this archive.
            use = v['geometry'][:,0]<.75
        owners.append(v['ids'][use]+len(rows))
        rows.extend((j,r) for r in range(n))
        actions.append(v['velocity'][use]*.5)
        x = np.zeros((int(use.sum()),WIDTH),np.float32)
        x[:,:18] = v['geometry'][use]
        if arm not in ('pair','geometry'):
            x[:,18:22] = v['context'][use]
        if arm in ('rgb','presence','wrong','center'):
            x[:,22:23] = v['rgb'][use]
        if arm in ('presence','wrong','center','prior'):
            name = 'presence' if arm=='prior' else arm
            x[:,23:] = v[name+str(fold)][use]
        features.append(x)
    owners = np.concatenate(owners)
    lengths = np.bincount(owners,minlength=len(rows))
    dim = int(lengths.max(initial=0))+1
    mask = np.zeros((len(rows),dim),bool)
    mask[:,0] = True
    x = np.zeros((len(rows),dim,WIDTH),np.float32)
    v = np.zeros((len(rows),dim,2),np.float32)
    rank = np.arange(len(owners))-np.repeat(np.cumsum(lengths)-lengths,lengths)+1
    order = owners.argsort(kind='stable')
    ix = (owners[order],rank)
    mask[ix] = True
    x[ix] = np.concatenate(features)[order]
    v[ix] = np.concatenate(actions)[order]
    return Examples(rows,torch.from_numpy(x),torch.from_numpy(mask),torch.from_numpy(v))


def targets(packets,frames,sites,positions):
    """Training-only moving and stationary correspondences, from visible overlaps."""
    out = {}
    for j in frames:
        table = packets[j]
        for row in sites[j]:
            if row['step']!=1:
                continue
            start,n = row['source']
            columns = positions['source'][start:start+n]//16
            index = table['index'].ravel()[columns]
            ids,counts = np.unique(index[index>=0],return_counts=True)
            for group,mass in zip(ids,counts):
                if table['kind'][group]!=row['cls']:
                    continue
                key = (j,int(group))
                if key not in out or out[key][0]<mass:
                    out[key] = (int(mass),np.asarray([row['dx'],row['dy']],np.float32))
    return {key:t[1] for key,t in out.items()}


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(WIDTH,24),nn.SiLU(),nn.Linear(24,1))
        self.register_buffer('mean',torch.zeros(WIDTH))
        self.register_buffer('scale',torch.ones(WIDTH))

    def setup(self,batch):
        mask = batch.mask.clone()
        mask[:,0] = False
        v = batch.features[mask]
        if not len(v):
            raise ValueError('No training associations')
        self.mean.copy_(v.mean(0))
        self.scale.copy_(v.std(0,unbiased=False).clamp_min(.001))

    def forward(self,x,valid):
        normalized = ((x-self.mean)/self.scale).clamp(-5.,5.)
        score = self.score(normalized).squeeze(-1)
        # The static option sets the reference. All relative logits are learned.
        raw = torch.cat((torch.zeros_like(score[:,:1]),score[:,1:]),1)
        return raw.masked_fill(~valid,-torch.inf)


def objective(logits,delta,truth,valid):
    """Match correct displacements within a voxel and price distant errors in metres."""
    cost = torch.linalg.vector_norm(delta-truth[:,None],dim=-1)
    desired = (-cost/.4).masked_fill(~valid,-torch.inf).softmax(1)
    divergence = -(desired*logits.log_softmax(1).masked_fill(~valid,0.)).sum(1)
    regret = (cost*logits.softmax(1)).sum(1)-cost.masked_fill(~valid,torch.inf).amin(1)
    return (regret+.4*divergence).mean()


def fit(batch,labels,seed,epochs=60):
    torch.manual_seed(268+seed)
    model = Rank()
    model.setup(batch)
    ids = [i for i,k in enumerate(batch.rows) if k in labels]
    if not ids or set(labels)-set(batch.rows):
        raise ValueError('Unpaired or foreign motion label')
    truth = torch.from_numpy(np.stack([labels[batch.rows[i]] for i in ids]))
    x,v,valid = batch.features[ids],batch.displacement[ids],batch.mask[ids]
    history = []
    opt = torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(x,valid)
        loss = objective(logits,v,truth,valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        history.append(loss.item())
    return model.eval(),history


@torch.no_grad()
def estimate(model,batch):
    logits = model(batch.features,batch.mask)
    p = logits.softmax(1)
    i = torch.arange(len(p))
    v = batch.displacement
    best = v[i,logits.argmax(1)]
    mean = (v*p[...,None]).sum(1)
    # Posterior medoid, in the same metric as the main diagnostic.
    risk = torch.bmm(torch.cdist(v,v),p[:,:,None]).squeeze(2)
    medoid = v[i,risk.masked_fill(~batch.mask,torch.inf).argmin(1)]
    return torch.stack([best,mean,medoid],1).numpy()*2.,p[:,0].numpy()
