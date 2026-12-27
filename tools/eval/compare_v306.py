"""Swap only the image observation rule at the complete migrated output."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v306 as train

x,t,joint,old,law = train.x,train.t,train.joint,train.old,train.law
require,digest = train.require,train.digest
ARMS = ('base','previous','off',*law.ARMS,'mean','reverse','shift')
TEST = dict(mean='height_mean',reverse='height_reverse',shift='height_image')


def files(name):
    paths = [Path(__file__),Path('experiment_reports/v305')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(train.ROOT/k/str(fold)/'record.json' for k in law.ARMS)
    return {**joint.files(name),**train.files(),**{str(p):digest(p) for p in paths}}


def setup(net,data,groups,name):
    inputs = train.files()
    result = {}
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        updates = {arm:train.read(arm,k,a,b,net.signature['checkpoint'],inputs) for arm in law.ARMS}
        result[i] = train.setup(net,a,b,k),updates
    return result


def trace(key,updates):
    return (updates['aligned'],TEST[key]) if key in TEST else (updates[key],law.STUDENT.get(key,'height'))


def variants(raw,fields,heads,updates):
    yield 'previous',[mod.volume(raw,fields['height'],2) for _,mod in heads]
    yield 'off',[raw.float().softmax(-1).half().contiguous()]*2
    for arm in ARMS[3:]:
        update,key = trace(arm,updates)
        yield arm,[update.volume(raw,fields[key])]*2


@torch.inference_mode()
def run(net,name,args):
    root = args.out/name
    require(not root.exists(),'New experiment only')
    sources = files(name)
    data,images,gt,groups,legacy = joint.temporal.ref.dataset(name,net)
    study = setup(net,data,groups,name)
    plan = old.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((len(ARMS),2,n,2,2),'f8')
    scenes = sorted(set(data.scenes))
    events = np.zeros((len(ARMS),2,len(scenes),4,18,18,18),'i8')
    original,active = joint.Memory(),joint.Memory()
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        group = groups[j]
        visual,updates = study[group]
        pupils,heads,constant,motion = visual
        raw_frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda')) if data.geometry['gaps'][j,0]>0. else None
        preds = [[] for _ in ARMS]
        def decode(arm,observations,clocks,tracks):
            i = ARMS.index(arm)
            for seed,((cfg,_),a,link) in enumerate(zip(clocks,observations,tracks)):
                b = a if step.cold else states[arm,seed]
                preds[i].append(joint.predict(a,b,maps,step,cfg,link))
                if link is not None:
                    stats[i,seed,j] = [[len(p.site),p.weight.sum()] for p in link]
                states[arm,seed] = a
        model,clocks = legacy[group]
        prim,initial = model(*raw_frame)
        tracks = original.observe(prim,data,step,motion,False)
        decode('base',[mod.volume(prim,initial,2) for _,mod in clocks],clocks,[tracks[0]]*2)
        raw,cues = train.observe(net,raw_frame,visual,step.cold,True)
        paths = active.observe(raw,data,step,motion,False)
        for arm,readout in variants(raw,cues,heads,updates):
            decode(arm,readout,heads,paths[1:])
        cm[:,:,j],changes = joint.temporal.score(preds,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in preds for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),flush=True)
        del preds
    joint.compare(cm,ARMS,name,[('previous','v305','constant_latest')])
    require(sources==files(name),'Changed sources')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    model = x.backbone(args.source)
    for part in args.names:
        run(model,part,args)
        gc.collect()
        torch.cuda.empty_cache()
