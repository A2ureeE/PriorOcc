"""Freeze temporal weights to isolate information in a registered camera field."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import json
import gc
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v287 as replay, field_v290 as field

ref,t,x,bank = replay.ref,replay.t,replay.x,replay.bank
require,digest,fits = ref.require,ref.digest,field.fits


def inputs(name,arms):
    sources = {**fits.files(),**replay.provenance(name)}
    paths = [Path(__file__),Path(field.__file__)]
    for kind in sorted({k.split('_')[0] for k in arms}-{'legacy','oldflat'}):
        for fold in (range(4) if name=='train' else (-1,)):
            paths.append(fits.ROOT/kind/str(fold)/'record.json')
    return {**sources,**{str(p):digest(p) for p in paths}}


def subjects(name,data,folds,arms):
    bundles = {}
    for i in set(folds):
        fold = i if name=='train' else -1
        train,hold = (list(range(242)),[]) if fold==-1 else fits.split(data,folds,fold)
        by_mode = {}
        for arm in arms:
            kind = arm.split('_')[0]
            if kind not in by_mode:
                by_mode[kind] = field.load(arm,fold,train,hold)
        bundles[i] = by_mode
    return bundles


def predict(camera,view,heads,students,states,step,arms,inspect):
    mat,fields = field.decompose(view.model,view.prior,*camera)
    raw = view.model.spatial(field.visual.distribute(mat,'blind'))[0]
    answers = []
    for key in arms:
        prior = students[key.split('_')[0]]
        hint = field.trace(key,mat,fields,prior,inspect)
        for s,(head,mod) in enumerate(heads):
            now = mod.volume(raw,hint,2)
            prev = now if step.cold else states[key,s]
            got = t.kernel.predict((prev,now),step.pose,head,first=step.cold)
            states[key,s] = now
            answers.append(got)
    return answers


def write(root,data,folds,name,arms,cm,smoke,sources,start,checks):
    pos = np.arange(cm.shape[2])
    root.mkdir(parents=True)
    path = root/'counts.npz'
    np.savez_compressed(path,cm=cm,arms=arms,positions=pos,tokens=data.geometry['tokens'][pos],
                        scenes=np.asarray(data.scenes)[pos],folds=folds[pos],
                        anchors=np.asarray([j in data.anchors for j in pos]))
    meta = dict(inputs=sources,name=name,outputs={'counts':digest(path)},smoke=smoke,reference=checks,
                seconds=monotonic()-start,frames=len(pos),arms=arms)
    (root/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(name,checks,round(meta['seconds'],2),flush=True)


@torch.inference_mode()
def run(net,name,args):
    root = args.out/name
    require(not root.exists() and args.arms[0]=='legacy' and len(set(args.arms))==len(args.arms),
            'New replay with one original reference')
    sources = inputs(name,args.arms)
    data,images,gt,folds,models = ref.dataset(name,net)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    all_students = subjects(name,data,folds,args.arms)
    n = 6 if args.smoke else len(data.ids)
    cm = np.zeros((len(args.arms),2,n,5,18,18),'i4')
    start = monotonic()
    states = {}
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'History leak')
        if step.cold:
            states.clear()
        view,heads = models[folds[j]]
        values = predict(x.c.frame(images,j),view,heads,all_students[folds[j]],states,step,args.arms,
                         step.cold or args.smoke)
        cm[:,:,j] = bank.count(values,step).reshape(len(args.arms),2,5,18,18)
        if j%40==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    checks = replay.verify(name,data,cm,folds,np.arange(n))
    require(sources==inputs(name,args.arms),'Changed predictor')
    write(root,data,folds,name,args.arms,cm,args.smoke,sources,start,checks)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arms',nargs='+',choices=field.ARMS,default=list(field.ARMS))
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    opt = parser.parse_args()
    net = x.backbone(opt.source)
    for name in opt.names:
        run(net,name,opt)
        gc.collect()
        torch.cuda.empty_cache()
