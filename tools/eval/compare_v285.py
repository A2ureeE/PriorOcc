"""Two observed worlds. Both anchors can emit into the same future."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import history_v285 as hist, allocation_v285 as move, route_v285 as route
from tools.eval import dev_v282 as transfer

trial,dev = transfer.trial,transfer.dev
x,t,fc = trial.x,trial.t,trial.fc
require,digest,SEEDS = trial.require,trial.digest,trial.SEEDS
# (present to t, earlier to t), None retains the observation at its measured location.
CASES = dict(still=(None,None),current=('contract',None),align=(None,'align'),
             correct=('contract','align'),both=('contract','contract'),reverse=('contract','back'),
             mixture=('split',None),mixboth=('split','split'),mixalign=('split','align'),
             stop=('contract','observed'),late=('contract','split'),early=('split','contract'))


def files(name):
    paths = [Path(m.__file__) for m in (hist,move,route,trial,trial.view,dev,transfer,t.kernel,fc)]
    paths += [Path(__file__),hist.OUT/(name+'.json'),dev.features.OUT,
              Path('experiment_reports')/('v280' if name=='train' else 'v282')/'record.json']
    if name=='train':
        paths += [trial.cache.artifact(j) for j in range(4)]
    else:
        paths += [dev.classifier.OUT,Path('experiment_reports')/transfer.MODELS['prior']/'results.json']
    return {str(p):digest(p) for p in paths}


def dataset(name,net):
    if name=='train':
        data,pack = x.f.labels.open_train()
        folds = x.outer.grouping(data)
        subjects = trial.models(net,data,folds)
    else:
        pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
        data = t.split_data(name,pack)
        heads,_,ids = transfer.load(net,'prior')
        np.testing.assert_array_equal(ids['tokens'],data.geometry['tokens'])
        np.testing.assert_array_equal(ids['indices'],data.ids)
        views = trial.view.View(net,dev.classifier.load('center'),'blind','original',True)
        folds = np.zeros(len(data.ids),int)
        subjects = {0:(views,heads)}
    return data,dev.features.attach(data),t.train.score_targets(pack,data.ids),folds,subjects


def actions(name,j,history,token):
    require(history[str(j)]['token']==token,'Changed scene order')
    links = hist.load(name,j,history)
    return {(i,key):move.prepare(links[i],key,bool(i)).to('cuda')
            for i in range(2) for key in sorted({z[i] for z in CASES.values() if z[i]})}


def predict(prev,now,pose,cfg,plans,cold,check):
    answer = t.kernel.predict((prev,now),pose,cfg,first=cold)
    if plans is None:
        return np.broadcast_to(answer.cpu().numpy()[None],(len(CASES),*answer.shape)),None
    maps = route.trajectory(pose,200,200,now.device)
    updates = {(0,None):move.blank(now),(1,None):move.blank(prev,True)}
    for (i,name),plan in plans.items():
        updates[i,name] = move.transfer(prev if i else now,plan)
    if check:
        empty = route.predict(prev,now,maps,cfg,updates[0,None],updates[1,None])
        require(torch.equal(empty,answer),'Changed time head')
        original = trial.route.predict(prev,now,maps,cfg,updates[0,'contract'])
    generated,log = [],[]
    stamp = {}
    for key,(a,b) in CASES.items():
        first,second = updates[0,a],updates[1,b]
        out = answer if key=='still' else route.predict(prev,now,maps,cfg,first,second)
        if check and key=='current':
            require(torch.equal(original,out),'Changed v28.0 prediction')
        # At t=0 movement depends only on the observed displacement and departed fraction.
        group = {None:0,'contract':1,'observed':1,'align':2,'split':2,'back':3}[b]
        if check and group in stamp:
            require(torch.equal(out[0],stamp[group]),'Future affected the present')
        stamp[group] = out[0]
        generated.append(out)
        log.append(torch.stack([first.totals,second.totals]))
    scores = torch.stack(log).cpu().numpy()
    require(np.isfinite(scores).all() and scores[...,5].max()<2.e-6 and scores[...,4].min()>-.01,
            'Invalid joint probability')
    return torch.stack(generated).cpu().numpy(),scores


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
        for arm in range(len(answers)):
            got = answers[arm,k].ravel()[indices]
            joint = code+got
            count[arm,k] = np.bincount(joint,minlength=324).reshape(18,18)
            if k:
                matrix[arm,k-1] += np.bincount(prior+joint[common],minlength=5832).reshape(18,18,18)


def validate(name,counts,positions,tokens):
    root = Path('experiment_reports')/('v280' if name=='train' else 'v282')
    result = json.loads((root/'record.json').read_text())
    require(digest(root/'counts.npz')==result['outputs']['counts'],'Changed reference')
    with np.load(root/'counts.npz',allow_pickle=False) as file:
        reference = file['cm']
        if name=='test':
            reference = reference[list(file['models']).index('prior')]
        np.testing.assert_array_equal(tokens,file['tokens'][positions])
        reference = reference[[list(file['arms']).index(k) for k in ['still','raw']]][:,:,positions]
    np.testing.assert_array_equal(counts[:2].sum(-1),reference.sum(-1))
    minimum = np.abs(reference.astype('i8')-counts[:2]).sum((2,3,4,5))//2
    require(np.all(minimum/counts[0,0].sum()<.00001),'Different control replay')
    return minimum.tolist()


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'New replay required')
    name = args.name
    sources = files(name)
    data,images,gt,folds,models = dataset(name,x.backbone(args.source))
    history = hist.read(name)
    scenes = sorted(set(data.scenes))
    positions = np.arange(6 if args.smoke else len(data.ids))
    counts = np.zeros((len(CASES),len(SEEDS),len(positions),5,18,18),'i4')
    events = np.zeros((len(CASES),len(SEEDS),len(scenes),4,18,18,18),'i4')
    stats = np.zeros((len(positions),len(SEEDS),len(CASES),2,6))
    start = time.monotonic()
    for j in positions:
        cold = x.begin(data,j,j-1)
        if cold:
            state = {}
        else:
            require(folds[j]==folds[j-1],'Model boundary')
        seen = data.geometry['gaps'][j,0]>0.
        require(seen==(str(j) in history),'Gap mismatch')
        plans = actions(name,j,history,data.geometry['tokens'][j]) if seen else None
        pose = t.get_pose(data.geometry,j)
        view,heads = models[folds[j]]
        raw,trace = view(*x.c.frame(images,j))
        predictions = []
        for s,(config,mod) in enumerate(heads):
            now = mod.volume(raw,trace,2)
            prev = now if cold else state[s]
            labels,table = predict(prev,now,pose,config,plans,cold,(j%20<4 or args.smoke))
            if table is not None:
                stats[j,s] = table
            state[s] = now
            predictions.append(labels)
        for s,labels in enumerate(predictions):
            transition(data,gt,j,labels,counts[:,s,j],events[:,s,scenes.index(data.scenes[j])])
        if j%20==0:
            print(j,round(time.monotonic()-start,2),flush=True)
    for r in (counts,events):
        require(np.array_equal(r.sum(-1),np.broadcast_to(r[0,0].sum(-1),r.shape[:-1])),
                'Different scoring population')
    tokens = data.geometry['tokens'][positions]
    check = validate(name,counts,positions,tokens)
    require(files(name)==sources,'Changed inputs')
    args.out.mkdir(parents=True)
    paths = {k:args.out/(k+'.npz') for k in ['counts','events','accounting']}
    np.savez_compressed(paths['counts'],cm=counts,arms=list(CASES),positions=positions,folds=folds[positions],
                        scenes=np.asarray(data.scenes)[positions],tokens=tokens,
                        anchors=np.array([j in data.anchors for j in positions]))
    np.savez_compressed(paths['events'],cm=events,arms=list(CASES),scenes=scenes)
    np.savez_compressed(paths['accounting'],mass=stats,arms=list(CASES))
    stamp = dict(name=name,smoke=args.smoke,frames=len(positions),arms=CASES,inputs=sources,
                 outputs={k:digest(v) for k,v in paths.items()},reference=check,seconds=time.monotonic()-start)
    (args.out/'record.json').write_text(json.dumps(stamp,indent=2,allow_nan=False)+'\n')
    print(check)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--name',choices=['train','test'],required=True)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
