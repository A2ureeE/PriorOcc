"""Supervise future predictions without rewriting observed source identities.

Training only. All policies use the ordinary two-path decoder at inference.
Ground truth affects which gradients reach the current frame, never path values.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

MODES = ('now','future','guard','strict')
SAMPLES = 2048


def pack_targets(table, selected, target, labels, visible):
    """Return the two registered origins, local origin, target and both source labels."""
    nz = labels.shape[-1]
    xy, z = np.divmod(selected,nz)
    world, old = (table[xy,:2]*nz+z[:,None]).T
    def at(site):
        keep = (site>=0) & visible.ravel()[site.clip(min=0)]
        # nuScenes stores unsigned bytes. In NumPy 2 the -1 branch would wrap
        # to 255 and falsely treat a hidden origin as a known contradiction.
        truth = labels.ravel()[site.clip(min=0)].astype(np.int32)
        return np.where(keep & (truth<18),truth,-1)
    return np.stack([world,old,selected,target,at(world),at(selected)],-1).astype(np.int32)


def prepare(mode,pack,train,labels,masks,device):
    from tools.eval import forecast_paths as fp
    if mode not in MODES or any(bool(pack['is_val'][i]) for i in train):
        raise ValueError('Use the designated training split only')
    scenes,anchors = fp.tr.fc.chronology(pack,train)
    if len(anchors)!=206 or len(set(scenes))!=6:
        raise ValueError('Expected mini fold 5')
    times = fp.frame_times(pack)
    destinations = {}
    for i in train:
        destinations[i] = np.flatnonzero(masks[i].numpy().ravel() & (labels[i].numpy().ravel()<18))
    rows = {}
    for j in anchors:
        a = train[j]
        history = train[j-2:j+1]
        if list(train[j-2:j+5])!=list(range(a-2,a+5)):
            raise ValueError('Discontinuous training history')
        delta = fp.ego_motion.extrapolate(pack['prev2cur'][history[1:]].numpy(),
                                         np.diff([times[i] for i in history]),'acceleration')
        rng = np.random.default_rng(311+a)
        now,mask = labels[a].numpy(),masks[a].numpy()
        data = []
        for k in range(5):
            lead = 0 if mode=='now' else k
            frame = train[j+lead]
            selected = rng.choice(destinations[frame],SAMPLES,replace=False)
            target = labels[frame].numpy().ravel()[selected]
            table = fp.indices(delta,lead,*now.shape[:2],'cpu').numpy()
            data.append(pack_targets(table,selected,target,now,mask))
        rows[a] = torch.from_numpy(np.stack(data)).to(device)
    return rows


def active(mode,source,y):
    """The same forward values are used in every arm. Only the gradient may change."""
    same = source==y[...,None]
    if mode=='strict':
        return same
    if mode=='guard':
        return same | (source<0)
    if mode in ('future','now'):
        return torch.ones_like(same)
    raise ValueError(mode)


def votes(mode,current,previous,rows):
    if current.shape!=previous.shape or current.ndim!=5 or current.size(0)!=1 or current.size(-1)!=18:
        raise ValueError('Expected a single pair of XYZ18 frames')
    nx,ny,nz = current.shape[1:4]
    world,old,local,y = rows[...,:4].long().unbind(-1)
    def get(frame,first):
        ids = torch.stack((first,local),-1)
        i = ids.clamp_min(0)
        p = frame[0,i//(ny*nz),i//nz%ny,i%nz].float().softmax(-1)
        return p * (ids>=0)[...,None]
    new = get(current,world)
    keep = active(mode,rows[...,4:],y)
    new = torch.where(keep[...,None],new,new.detach())
    history = get(previous.detach(),old)
    return torch.stack((new,history),3).flatten(2,3), y


def batched(head,p):
    """The five dual or flux calls in one tensor. Tested against PathHead.forward."""
    if head.mode not in ('dual','flux') or p.shape[0]!=5 or p.shape[2:]!=(4,18):
        raise ValueError('Expected five steps with four class distributions')
    p = p/p.sum(-1,keepdim=True).clamp_min(1e-8)
    x = p.unflatten(2,(2,2))
    weights = head.routes.softmax(-1).view(5,1,2,2,1)
    votes = (x*weights).sum(3)
    if head.mode=='flux':
        a,b = x.unbind(3)
        valid = (a.amax(-1,keepdim=True)>0) & (b.amax(-1,keepdim=True)>0)
        delta = (a-b)*valid
        mag = head.agreement.index_select(-1,head.groups)[:,None]
        sign = head.direction.index_select(-1,head.groups)[:,None]
        votes = votes*(mag*delta.abs()+sign*delta).exp()
    score = votes.sum(2)*head.bias.exp()
    return score/score.sum(-1,keepdim=True).clamp_min(1e-10)


def objective(p,y):
    """Mean of horizon-wise NLL plus present-class log IoU."""
    hit = p.gather(2,y[...,None]).squeeze(-1)
    tp = p.new_zeros((len(p),18)).scatter_add_(1,y,hit)
    gt = torch.zeros_like(tp).scatter_add_(1,y,torch.ones_like(hit))
    union = gt+p.sum(1)-tp
    present = gt[:,:17]>0
    score = tp[:,:17].clamp_min(1e-8).log()-union[:,:17].clamp_min(1.).log()
    return -hit.clamp_min(1e-8).log().mean()-((score*present).sum(1)/present.sum(1).clamp_min(1)).mean()


def make_head(device):
    from tools.eval import forecast_paths as fp
    head = fp.PathHead('flux')
    head.occupancy = fp.PathHead('dual')
    return head.to(device)


def loss(head,mode,model,pack,a,current,rows):
    from tools.eval import forecast_paths as fp
    bench = fp.tr.bench
    device = current.device
    with torch.no_grad():
        features = bench.frame_features(pack,a-1,device,model.variant)
        rays = bench.make_frustum_ego(pack['s2e'][a-1],pack['K'][a-1],device)
        training = model.training
        try:
            previous = model.eval()(features,rays)
        finally:
            model.train(training)
    x,y = votes(mode,current,previous,rows)
    return .5*(objective(batched(head,x),y)+objective(batched(head.occupancy,x),y))


def save(head,pack,rows,model,seed,epochs,mode,checkpoint,folder):
    from tools.eval import forecast_paths as fp
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/(checkpoint.stem+'.json')
    dual,flux = head.occupancy.record(),head.record()
    routes = dict(dual=dual,flux=flux,fixed_flux=dict(occupancy=dual,semantic=flux))
    record = dict(model=model,seed=seed,fold=5,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  train_scenes=sorted({pack['scenes'][a] for a in rows}),
                  calibration=fp.calibration_hash(pack,model=model),ego='acceleration',
                  epochs=epochs,samples=SAMPLES,train_anchors=len(rows),temporal=mode,routes=routes)
    with path.open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)
