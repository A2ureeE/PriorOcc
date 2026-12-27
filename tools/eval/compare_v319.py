"""Replay surface-conditioned appearance and re-estimate the whole observed trajectory."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v319 as train, fit_v312 as ref

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
require,digest,layer = train.require,train.digest,train.layer
ARMS = ('base','refit',*layer.ARMS,'shift','residual_shift','reverse','residual_reverse')


def files(name):
    paths = [Path(__file__),Path(train.__file__),Path(ref.__file__),Path('experiment_reports/v312')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(train.ROOT/k/str(fold)/'record.json' for k in layer.ARMS)
        paths.append(ref.ROOT/'refit'/str(fold)/'record.json')
    return {**joint.files(name),**train.files(),**ref.files(),**{str(p):digest(p) for p in paths}}


def setup(net,data,groups,name):
    result = {}
    inputs,prior = train.files(),ref.files()
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        source = net.signature['checkpoint']
        models = ref.read('refit',k,a,b,source,prior)
        heads = [t.kernel.prepare(h) for h in models]
        students,mods,constant = train.setup(net,a,b,k)
        coeff = {arm:train.read(arm,k,a,b,source,inputs) for arm in layer.ARMS}
        moves = joint.fit.read('motion',k,a,b,source,joint.fit.files(),joint.fit.ROOT)
        result[i] = students,mods,constant,coeff,heads,moves
    return result


def images_at(net,frame,students,constant,coeff,check):
    pack = layer.prepare(net,frame,students,constant,check,True)
    for arm in ARMS[1:]:
        source = arm.replace('reverse','surface').replace('shift','surface')
        weight = constant if arm=='refit' else coeff[source]
        key = arm.replace('reverse','surface')
        grid = layer.write(pack,key,-weight if 'reverse' in arm else weight)
        if check:
            error = (grid - pack.grid).sum((2,3)).abs() / pack.grid.abs().sum((2,3)).clamp_min(1.)
            require(error.max()<2.e-5 and grid.isfinite().all(),'Nonconserving feature transfer')
        yield arm,net.spatial(grid)[0],pack.cue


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
    streams = {k:joint.Memory() for k in ARMS}
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        group = groups[j]
        students,mods,constant,coeff,heads,motion = study[group]
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        model,clocks = legacy[group]
        prim,initial = model(*frame)
        tracks = streams['base'].observe(prim,data,step,motion,False)
        preds = {k:[] for k in ARMS}
        for s,(clock,mod) in enumerate(clocks):
            a = mod.volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clock,tracks[0]))
            states[s] = a
            if tracks[0] is not None:
                stats[0,s,j] = [[len(h.site),h.weight.sum()] for h in tracks[0]]
        for arm,raw,cue in images_at(net,frame,students,constant,coeff,step.cold):
            paths = streams[arm].observe(raw,data,step,motion,False)
            for s,clock in enumerate(heads):
                link = paths[s+1]
                now = mods[s][1].volume(raw,cue,2)
                saved,prev,first,second = ref.packet(now,states.get((s,arm)),cue,step,maps,link)
                states[s,arm] = saved
                if link is None:
                    vol = t.kernel.predict((prev,now),step.pose,clock,first=step.cold)
                else:
                    vol = old.route.predict(prev,now,maps,clock,first,second)
                    stats[ARMS.index(arm),s,j] = [[len(h.site),h.weight.sum()] for h in link]
                preds[arm].append(vol)
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    joint.compare(cm,ARMS,name,[('refit','v312','refit')])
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
