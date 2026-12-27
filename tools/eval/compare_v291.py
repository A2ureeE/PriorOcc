"""Replay the same refitted student with and without both moving sources.

No forecast is fed back. Pairing, visibility and link decisions use no
information from the scoring mask, labels or frames after the anchor.
"""
from pathlib import Path
from time import monotonic
import json
import sys
import gc
from argparse import ArgumentParser
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v290 as blind, refit_v291 as fit

field,ref,bank,x,t = blind.field,blind.ref,blind.bank,blind.x,blind.t
hist,route,move = ref.hist,ref.route,ref.move
digest,require = ref.digest,ref.require
ARMS = ('legacy','refitted',*fit.ARMS[1:])
ROUTES = ('still','mixboth')


def trained_key(arm):
    return 'legacy' if arm=='refitted' else arm


def inputs(name,arms):
    sources = {**fit.inputs(),**blind.inputs(name,[trained_key(k) for k in arms])}
    paths = [Path(__file__)]
    for fold in (range(4) if name=='train' else (-1,)):
        for arm in arms[1:]:
            paths.append(fit.ROOT/trained_key(arm)/str(fold)/'record.json')
    return {**sources,**{str(p):digest(p) for p in paths}}


def readouts(data,folds,name,models,arms):
    heads = {}
    sources = fit.inputs()
    for i,(view,old) in models.items():
        k = i if name=='train' else -1
        train,hold = (list(range(242)),[]) if k==-1 else fit.fits.split(data,folds,k)
        heads[i] = {'legacy':old}
        for key in arms[1:]:
            item = fit.record(trained_key(key),k,train,hold,view.model.signature['checkpoint'],sources)
            heads[i][key] = fit.decode(item)
    return heads


def motion(name,j,history,data,pose):
    seen = data.geometry['gaps'][j,0]>0.
    require(seen==(str(j) in history),'Gap mismatch')
    if not seen:
        return None
    require(data.geometry['tokens'][j]==history[str(j)]['token'],'Motion order')
    links = hist.load(name,j,history)
    both = [move.prepare(links[k],'split',bool(k)).to('cuda') for k in range(2)]
    return (route.trajectory(pose,200,200,torch.device('cuda')),*both)


def decode(now,prev,config,step,plans):
    simple = t.kernel.predict((prev,now),step.pose,config,first=step.cold)
    if plans is None:
        return simple,simple
    maps,a,b = plans
    updated = route.predict(prev,now,maps,config,move.transfer(now,a),move.transfer(prev,b))
    return simple,updated


def predict(camera,view,heads,students,states,step,plans,arms,inspect):
    mat,sensors = field.decompose(view.model,view.prior,*camera)
    raw = view.model.spatial(field.visual.distribute(mat,'blind'))[0]
    pair = [[],[]]
    for key in arms:
        arm = trained_key(key)
        hint = field.trace(arm,mat,sensors,students[arm.split('_')[0]],inspect)
        for s,(head,mod) in enumerate(heads[key]):
            now = mod.volume(raw,hint,2)
            prev = now if step.cold else states[key,s]
            for group,answer in zip(pair,decode(now,prev,head,step,plans)):
                group.append(answer)
            states[key,s] = now
    return pair


def write(root,data,folds,name,arms,cm,smoke,sources,start,baseline):
    pos = np.arange(cm.shape[2])
    checks = blind.replay.verify(name,data,cm,folds,pos,arm=baseline)
    root.mkdir(parents=True)
    path = root/'counts.npz'
    np.savez_compressed(path,cm=cm,arms=arms,positions=pos,tokens=data.geometry['tokens'][pos],
                        scenes=np.asarray(data.scenes)[pos],folds=folds[pos],
                        anchors=np.asarray([j in data.anchors for j in pos]))
    meta = dict(inputs=sources,name=name,outputs={'counts':digest(path)},smoke=smoke,reference=checks,
                seconds=monotonic()-start,frames=len(pos),arms=arms,baseline=baseline)
    (root/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(name,baseline,checks,round(meta['seconds'],2),flush=True)


@torch.inference_mode()
def run(net,name,args):
    require(not any((args.out/k/name).exists() for k in ROUTES) and args.arms[0]=='legacy'
            and len(set(args.arms))==len(args.arms),'New paired replay only')
    sources = inputs(name,args.arms)
    data,images,gt,folds,models = ref.dataset(name,net)
    history = hist.read(name)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    students = blind.subjects(name,data,folds,[trained_key(k) for k in args.arms])
    all_heads = readouts(data,folds,name,models,args.arms)
    n = 6 if args.smoke else len(data.ids)
    cm = np.zeros((2,len(args.arms),2,n,5,18,18),'i4')
    start = monotonic()
    states = {}
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'Nonconsecutive history')
        if step.cold:
            states.clear()
        plans = motion(name,j,history,data,step.pose)
        key = folds[j]
        pair = predict(x.c.frame(images,j),models[key][0],all_heads[key],students[key],states,step,
                       plans,args.arms,step.cold or args.smoke)
        for index,values in enumerate(pair):
            cm[index,:,:,j] = bank.count(values,step).reshape(len(args.arms),2,5,18,18)
        if plans is None:
            np.testing.assert_array_equal(cm[0,:,:,j],cm[1,:,:,j])
        del pair,values
        if j%40==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(sources==inputs(name,args.arms),'Changed inputs')
    for index,baseline in enumerate(ROUTES):
        write(args.out/baseline/name,data,folds,name,args.arms,cm[index],args.smoke,sources,start,baseline)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    opt = parser.parse_args()
    net = x.backbone(opt.source)
    for name in opt.names:
        run(net,name,opt)
        gc.collect()
        torch.cuda.empty_cache()
