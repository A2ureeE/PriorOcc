"""Causal sparse world-current transport with frozen cross-fitted weights.

The model only receives images, predicted movements and historical poses.
The truth-aligned voxel transition table is built after the entire frame's
predictions have been materialized. No signal enters the next observation.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import sequence_v279 as flow, predict_v266 as old
from tools.eval import route_v280 as route, exchange_v280 as ex

cache,t,digest,require = flow.cache,flow.t,flow.digest,flow.require
x,view,trained = cache.x,cache.control,cache.split.fitted
fc = t.fp.tr.fc
SEEDS = t.SEEDS
CASES = ('still','raw','reverse','depart','arrive','empty','hard3','bias',
         'aligned','shift','pair','oldshape')
MODES = {'depart':'leave','arrive':'arrive','empty':'empty'}
ROOT = Path('experiment_reports/v280')


def unpack(packet,cue,mode):
    part = packet[cue]
    mapping = np.pad(part['flow'][flow.ARMS.index(mode)],((0,1),(0,0)))
    return mapping[part['owner']]


def prepare(j,motion,older):
    record = flow.load('train',j,motion)
    forwards = unpack(record,'raw','continuous')
    options = {'raw':forwards,'reverse':-forwards,'hard3':unpack(record,'raw','hard3'),
               'pair':unpack(record,'raw','pair'),'oldshape':old.load('train',older,j)['base']}
    for name in ('bias','aligned','shift'):
        options[name] = unpack(record,name,'continuous')
    result = {k:ex.prepare(v).to('cuda') for k,v in options.items()}
    for k in MODES:
        result[k] = result['raw']
    require(set(result)==set(CASES)-{'still'},'Missing route')
    return result


def models(net,data,folds):
    subjects = {}
    for fold in range(4):
        train,hold = x.outer.split(data,folds,fold)
        path = cache.artifact(fold)
        meta = json.loads(path.read_text())
        require(digest(path.parent/'counts.npz')==meta['counts'] and meta['hold']==hold
                and meta['train']==train and net.signature['checkpoint']==meta['source'],'Fold mismatch')
        prior = trained.load('center',fold,train,hold)
        heads = [x.v.restore(meta['training']['only_prior'+str(s)]['config']) for s in SEEDS]
        subjects[fold] = view.View(net,prior,'blind','original',True),[(t.kernel.prepare(h),m) for h,m in heads]
    return subjects


def validate_reference(counts,positions,folds):
    check = []
    for fold in set(folds[positions]):
        path = cache.artifact(fold).parent/'counts.npz'
        with np.load(path,allow_pickle=False) as data:
            indices = np.flatnonzero(folds[positions]==fold)
            src = np.searchsorted(data['positions'],positions[indices])
            np.testing.assert_array_equal(data['positions'][src],positions[indices])
            for s in SEEDS:
                mode = 'only_prior'+str(s)+'-history'
                legacy = data['cm'][list(data['modes']).index(mode),src]
                current = counts[0,s,indices]
                np.testing.assert_array_equal(legacy.sum(-1),current.sum(-1))
                minimum = int(np.abs(legacy.astype('i8')-current).sum()//2)
                require(minimum/max(1,current.sum())<.0001,'Prior or time head changed')
                check.append(dict(fold=int(fold),seed=s,minimum=minimum,count=int(current.sum())))
    return check


def predicted(prev,now,pose,cfg,actions,first,inspect):
    """One label volume and four forecasts, with an identical current frame."""
    result = t.kernel.predict((prev,now),pose,cfg,first=first)
    if actions is None:
        return np.broadcast_to(result.cpu().numpy()[None],(len(CASES),*result.shape)),None
    maps = route.trajectory(pose,200,200,now.device)
    if inspect:
        empty = ex.prepare(np.zeros((200,200,2))).to(now.device)
        control = route.predict(prev,now,maps,cfg,ex.redistribute(now,empty))
        require(torch.equal(result,control),'Different warm readout')
    generated,totals = [result],[]
    for key in CASES[1:]:
        plan = actions[key]
        update = ex.redistribute(now,plan,MODES.get(key,'both'))
        answer = route.predict(prev,now,maps,cfg,update)
        generated.append(answer)
        totals.append(update.totals)
    full = torch.stack(generated)
    log = torch.stack(totals).cpu().numpy()
    require(torch.equal(full[:,0],result[0].expand_as(full[:,0])) and np.isfinite(log).all()
            and log[:,5].max()<2.e-6 and log[:,4].min()>-.01,'Current modified or invalid budgets')
    return full.cpu().numpy(),log


def transition(data,gt,j,answers,count,matrix):
    """Score on the official mask and separately on jointly visible aligned sites."""
    labels,masks = gt
    first = data.ids[j]
    truth0,mask0 = labels[first].numpy(),masks[first].numpy()
    past = np.where(mask0&(truth0<18),truth0,255).astype('u1')
    pose = np.eye(4)
    for k in range(5 if j in data.anchors else 1):
        t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
        q = data.ids[j+k]
        y = labels[q].numpy()
        valid = masks[q].numpy()&(y<18)
        indices = np.flatnonzero(valid)
        code = y.ravel()[indices].astype('i4')*18
        if k:
            pose = data.geometry['prev2cur'][j+k,1]@pose
            seen = fc.warp(past,fc.planar(pose),fill=255).ravel()[indices].astype('i4')
            common = seen<18
            prior = seen[common]*324
        for arm in range(len(CASES)):
            got = answers[arm,k].ravel()[indices]
            joint = code+got
            count[arm,k] = np.bincount(joint,minlength=324).reshape(18,18)
            if k:
                matrix[arm,k-1] += np.bincount(prior+joint[common],minlength=5832).reshape(18,18,18)


def files():
    paths = [Path(k.__file__) for k in (cache,flow,flow.p,old,route,ex,view,trained,x,t.kernel,fc)]
    paths += [Path(__file__),flow.OUT/'train.json',old.OUT/'train.json']+[cache.artifact(i) for i in range(4)]
    return {str(p):digest(p) for p in paths}


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and ex.MOBILE==cache.MOBILE,'Use a new study and matching label groups')
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    frames = view.prev.select(data,'pyramid')
    net = x.backbone(args.source)
    current = models(net,data,folds)
    sources = flow.read('train')
    older = old.read('train')
    scenes = sorted(set(data.scenes))
    positions = np.arange(6 if args.smoke else len(data.ids))
    counts = np.zeros((len(CASES),len(SEEDS),len(positions),5,18,18),'i4')
    events = np.zeros((len(CASES),len(SEEDS),len(scenes),4,18,18,18),'i4')
    mass = np.zeros((len(positions),len(SEEDS),len(CASES)-1,6))
    started = time.monotonic()
    for j in positions:
        cold = x.begin(data,j,j-1)
        if cold:
            state = {}
        else:
            require(folds[j]==folds[j-1],'Mixed prediction weights')
        pose = t.get_pose(data.geometry,j)
        obs,heads = current[folds[j]]
        raw,trace = obs(*x.c.frame(frames,j))
        actions = prepare(j,sources,older) if j in data.anchors else None
        answers = []
        for s,(config,mod) in enumerate(heads):
            now = mod.volume(raw,trace,2)
            prev = now if cold else state[s]
            labels,record = predicted(prev,now,pose,config,actions,cold,(j%20<3 or args.smoke))
            if record is not None:
                mass[j,s] = record
            state[s] = now
            answers.append(labels)
        # No temporal state is updated from these diagnostic outcomes.
        for s,labels in enumerate(answers):
            transition(data,gt,j,labels,counts[:,s,j],events[:,s,scenes.index(data.scenes[j])])
        if j%20==0:
            print(j,round(time.monotonic()-started,2),flush=True)
    for r in (counts,events):
        require(np.array_equal(r.sum(-1),np.broadcast_to(r[0,0].sum(-1),r.shape[:-1])),
                'Different scoring population')
    checks = validate_reference(counts,positions,folds)
    args.out.mkdir(parents=True)
    paths = {k:args.out/(k+'.npz') for k in ['counts','events','accounting']}
    np.savez_compressed(paths['counts'],cm=counts,arms=CASES,positions=positions,folds=folds[positions],
                        scenes=np.asarray(data.scenes)[positions],tokens=data.geometry['tokens'][positions],
                        anchors=np.array([j in data.anchors for j in positions]))
    np.savez_compressed(paths['events'],cm=events,arms=CASES,scenes=scenes)
    np.savez_compressed(paths['accounting'],mass=mass,arms=CASES[1:])
    stamp = dict(smoke=args.smoke,frames=len(positions),arms=CASES,inputs=files(),
                 outputs={k:digest(v) for k,v in paths.items()},reference=checks,seconds=time.monotonic()-started)
    (args.out/'record.json').write_text(json.dumps(stamp,indent=2,allow_nan=False)+'\n')
    print(checks)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
