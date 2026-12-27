"""Equivalence-preserving reuse of draws, poses and evaluation positions.

The predictor never receives a scoring position. Dense XYZ predictions
are decoded in all five horizons and only then passed to count(). One
split-specific plan may be reused across interventions on the same frames.
"""
from typing import NamedTuple
import numpy as np
import torch
from tools.eval import cross_v255 as x

t,tr,require = x.t,x.tr,x.require


class Frame(NamedTuple):
    index: int
    cold: bool
    maps: object
    samples: object


class Score(NamedTuple):
    index: int
    cold: bool
    pose: object
    visible: torch.Tensor
    truth: np.ndarray


def checked(gt,data,positions):
    labels,masks = gt
    require(positions and set(labels)==set(masks)=={data.ids[j] for j in positions},
            'Incomplete or foreign ground truth')
    last = None
    for j in positions:
        cold = x.begin(data,j,last)
        last = j
        i = data.ids[j]
        if j in data.anchors:
            t.mini_scores.validate_step(data.ids,data.scenes,j,4,data.anchors)
            require(not cold and j>=2 and data.geometry['gaps'][j].min()>0 and
                    list(data.ids[j:j+5])==list(range(i,i+5)),'Crossed recording')
        yield j,i,cold


def prepare_train(data,gt,frames,seeds):
    labels,masks = gt
    plan = []
    for j,i,cold in checked(gt,data,frames):
        maps,draws = None,{}
        if j in data.anchors:
            pose = t.get_pose(data.geometry,j)
            maps = torch.stack([t.fp.indices(pose,k,200,200,'cpu').T for k in range(5)]).int()
            for s in seeds:
                draws[s] = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,s)
        plan.append(Frame(j,cold,maps,draws))
    return plan


def prepare_eval(data,gt,frames):
    labels,masks = gt
    plan = []
    size = 640000
    for j,i,cold in checked(gt,data,frames):
        site,truth = [],[]
        for k in range(5 if j in data.anchors else 1):
            t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
            y = labels[i+k].numpy().reshape(-1)
            valid = masks[i+k].numpy().reshape(-1)
            idx = np.flatnonzero(valid&(y<18))
            site.append((idx+k*size).astype(np.int32))
            truth.append(y[idx].astype(np.int32)*18+k*324)
        plan.append(Score(j,cold,t.get_pose(data.geometry,j),
                          torch.from_numpy(np.concatenate(site)),np.concatenate(truth)))
    return plan


def count(readout,plan):
    """One confusion tensor for each dense prediction."""
    if not readout or any(v.dtype!=torch.uint8 or v.shape!=(5,200,200,16) for v in readout):
        raise ValueError('Expected complete predictions')
    indices = plan.visible.to(readout[0].device)
    scored = torch.stack([v.flatten().index_select(0,indices) for v in readout]).cpu().numpy()
    require(scored.max()<18,'Invalid prediction')
    joint = scored+plan.truth[None,:]
    return np.stack([np.bincount(row,minlength=1620).reshape(5,18,18) for row in joint]).astype(np.int32)


@torch.no_grad()
def samples(obs,data,plan,seeds):
    n = sum(step.maps is not None for step in plan)
    shape = (n,5,t.train.SAMPLES)
    bank = {s:(torch.empty(*shape,4,38,dtype=torch.float16),torch.empty(*shape,dtype=torch.long)) for s in seeds}
    at = 0
    for step in plan:
        raw,field = obs(*x.c.frame(data,step.index))
        if step.maps is not None:
            require(not step.cold and step.index in data.anchors,'Invalid anchor')
            maps = step.maps.to('cuda',dtype=torch.long)
            for s in seeds:
                ids,y = step.samples[s]
                ids = ids.cuda()
                votes = t.w.selected_votes(raw[None],last[None],maps[None],ids[None])
                trace = tr.gather(field,old,maps,ids,2)
                bank[s][0][at].copy_(torch.cat([votes.half(),trace],-1))
                bank[s][1][at].copy_(y)
            at += 1
        last,old = raw,field
    require(at==n and n>0,'No training starts')
    return bank


def fit(obs,data,plan,seeds=t.SEEDS,modes=('only_prior',)):
    bank = samples(obs,data,plan,seeds)
    heads,record = {},{}
    for s in seeds:
        xy = bank.pop(s)
        for mode in modes:
            label = mode+str(s)
            heads[label],record[label] = x.v.fit(xy,s,mode,False)
        del xy
    return heads,record


@torch.inference_mode()
def score(obs,data,plan,heads,verify=None):
    names = [name+'-'+view for name in heads for view in ('history','single','erase')]
    tally = np.zeros((len(names),len(plan),5,18,18),dtype=np.int32)
    configs = {k:t.kernel.prepare(h) for k,(h,_) in heads.items()}
    states = {}
    for slot,step in enumerate(plan):
        j,cold,pose = step.index,step.cold,step.pose
        raw,trace = obs(*x.c.frame(data,j))
        plain = raw.softmax(-1).half().contiguous()
        simple = (plain if cold else states['raw'],plain)
        readout = []
        for key,(_,mod) in heads.items():
            now = plain if mod.mode=='base' else mod.volume(raw,trace,2)
            pair = (now if cold else states[key],now)
            config = configs[key]
            cur = t.kernel.predict(pair,pose,config,first=cold)
            first = t.kernel.predict((now,now),pose,config,first=True)
            erased = t.kernel.predict(simple,pose,config,first=cold)
            if cold:
                require(torch.equal(cur,first),'First-frame history leak')
            if mod.mode=='base':
                require(torch.equal(cur,erased),'Base sees extra labels')
            readout.extend([cur,first,erased])
            states[key] = now
        states['raw'] = plain
        tally[:,slot] = count(readout,step)
        if verify is not None and (slot in (0,1,2,len(plan)-5) or cold):
            labels,masks = verify
            answers = [v.cpu().numpy() for v in readout]
            for k in range(5 if j in data.anchors else 1):
                i = data.ids[j+k]
                for n,arr in enumerate(answers):
                    ref = t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),arr[k])
                    np.testing.assert_array_equal(ref,tally[n,slot,k])
    require(np.array_equal(tally.sum(-1),np.broadcast_to(tally[0].sum(-1),tally.shape[:-1])),
            'Inconsistent scoring positions')
    return names,tally
