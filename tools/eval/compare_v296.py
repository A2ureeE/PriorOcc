"""Return one-frame alternatives to both time paths; recompute motion from each stream."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v293 as fast, compare_v291 as paired

ref,x,t,route = paired.ref,paired.x,paired.t,paired.route
require,digest,bank = paired.require,paired.digest,paired.bank


from tools.eval import compare_v294 as depth
visual,layer = depth.prior,depth.layer
ARMS = ('base','signed','signed_wrong','joint','mean','joint_wrong',
        'full','displaced','noempty','cue','full_cue','noempty_cue')


def files(name):
    records = [Path(__file__),Path(paired.__file__),Path(fast.__file__),fast.fast.SOURCE]
    records += [Path(k.__file__) for k in (fast.fast,fast.sparse,fast.reference.columns)]
    return {**paired.blind.replay.provenance(name),**visual.files(name,visual.trained.ROOT),
            **depth.files(name,depth.trained.ROOT),**{str(k):digest(k) for k in records}}


def variants(view,frame,studies,conditional,check):
    mat,cam = layer.field.decompose(view.model,view.prior,*frame)
    support = visual.layer.restrict(mat.sites,mat.physical,mat.valid,mat.loc)
    pack = layer.Packet(mat,cam,support)
    grid = layer.project(pack)
    chart = visual.layer.Chart(grid,cam,support,mat.scale)
    students,weights = studies
    designs = visual.build(chart,students,check)
    base = view.model.spatial(grid)[0]
    yield 'base',base,mat.field
    for key in visual.layer.ARMS:
        new = visual.layer.write(grid,designs[key][None],weights[key])
        yield key,view.model.spatial(new)[0],mat.field
    for key in ('full','displaced','noempty'):
        prob,atom = layer.reassign(pack,conditional[key],'normal',check)
        scores = view.model.spatial(layer.project(pack,prob))[0]
        yield key,scores,mat.field
        if key!='displaced':
            cue = layer.trace(pack,atom)
            if key=='full':
                yield 'cue',base,cue
            yield key+'_cue',scores,cue


def score(key,raw,cue,heads,states,history,data,step,maps):
    j = step.index
    observation = fast.reference.columns.compact(raw.float().softmax(-1).half().contiguous())
    links = history.step(observation.cpu().numpy(),data.geometry['prev2cur'][j],data.geometry['gaps'][j])
    require((links is None)==(maps is None),'Wrong available history')
    outputs = [[],[]]
    for s,(cfg,mod) in enumerate(heads):
        now = mod.volume(raw,cue,2)
        prev = now if step.cold else states[key,s]
        simple = t.kernel.predict((prev,now),step.pose,cfg,first=step.cold)
        outputs[0].append(simple)
        if links is None:
            outputs[1].append(simple)
        else:
            first = fast.sparse.transfer(now,links[0])
            second = fast.sparse.transfer(prev,links[1],True)
            outputs[1].append(route.predict(prev,now,maps,cfg,first,second))
        states[key,s] = now
    return outputs


@torch.inference_mode()
def run(net,name,args):
    require(not any((args.out/k/name).exists() for k in paired.ROUTES),'Fresh replay only')
    sources = files(name)
    data,images,gt,folds,models = ref.dataset(name,net)
    pre = visual.models(net,name,data,folds,visual.trained.ROOT)
    trained = depth.models(net,name,data,folds,depth.trained.ROOT)
    n = 6 if args.smoke else len(folds)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    cm = np.zeros((2,len(ARMS),2,n,5,18,18),'i4')
    histories = {arm:fast.fast.History() for arm in ARMS}
    states = {}
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'Invalid interval')
        if step.cold:
            states.clear()
        f = folds[j]
        view,heads = models[f]
        frame = x.c.frame(images,j)
        maps = None
        if data.geometry['gaps'][j,0]>0.:
            maps = route.trajectory(step.pose,200,200,torch.device('cuda'))
        results = {}
        for arm,raw,cue in variants(view,frame,pre[f],trained[f],step.cold):
            require(arm not in results,'Duplicate treatment')
            results[arm] = score(arm,raw,cue,heads,states,histories[arm],data,step,maps)
        require(set(results)==set(ARMS),'Missing conditions')
        for k in range(2):
            labels = [v for key in ARMS for v in results[key][k]]
            cm[k,:,:,j] = bank.count(labels,step).reshape(len(ARMS),2,5,18,18)
        del results,labels
        if j%30==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(sources==files(name),'Changed evidence')
    for i,baseline in enumerate(paired.ROUTES):
        paired.write(args.out/baseline/name,data,folds,name,ARMS,cm[i],args.smoke,sources,start,baseline)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    parser.add_argument('--smoke',action='store_true')
    options = parser.parse_args()
    net = x.backbone(options.source)
    for part in options.names:
        run(net,part,options)
        gc.collect()
        torch.cuda.empty_cache()
