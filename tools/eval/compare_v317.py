"""Isolate the information content of learned ray silence using frozen v31.2 decisions."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v315 as train, rays_v317 as teacher

ray, ref = teacher.ray, train.ref

x,t,joint,old = train.x,train.t,train.joint,train.old
require,digest = train.require,train.digest
ARMS = ('base','refit','raw',*ray.MODES,*('wrong_'+k for k in ray.MODES),'clear','roll')


def files(name):
    paths = [Path(__file__),Path(train.__file__),Path('experiment_reports/v312')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(teacher.ROOT/k/str(fold)/'record.json' for k in ray.TASKS)
        paths.extend(train.ref.ROOT/k/str(fold)/'record.json' for k in train.ref.law.LEGACY)
    return {**joint.files(name),**train.files(),**teacher.files(),**{str(p):digest(p) for p in paths}}


def setup(net,data,groups,name):
    prior = ref.files()
    result = {}
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        update = {}
        for arm in ref.law.LEGACY:
            models = ref.read(arm,k,a,b,net.signature['checkpoint'],prior)
            update[arm] = [t.kernel.prepare(m) for m in models]
        students = {mode:teacher.load(mode,k,a,b) for mode in ray.TASKS}
        result[i] = train.setup(net,a,b,k),update,students
    return result


def observe(net,frame,visual,students,check=False):
    layer = ref.tip.layer
    pupils,_,constant,_ = visual
    pack = layer.prepare(net,frame,pupils,check)
    raw = net.spatial(layer.write(pack,'constant',constant))[0]
    _,camera = ref.field.decompose(net,layer.trained.occupancy.model_defs.NoPrior(),*frame)
    cues = {'refit':pack.cue}
    for name,model in students.items():
        if name in ('clear','roll'):
            cues[name] = ray.evidence(model,camera,('absolute',),check)['absolute']
        else:
            values = ray.evidence(model,camera,check=check)
            prefix = 'wrong_' if name=='displaced' else ''
            cues.update({prefix+tag:q for tag,q in values.items()})
    return raw,cues


def variants(raw,mod,uncorrected,seed,memory,cues,step,maps,link,updates):
    for arm in ARMS[1:]:
        cfg = updates['raw' if arm=='raw' else 'refit'][seed]
        cue = cues['refit' if arm=='raw' else arm]
        current = mod.volume(raw,cue,2) if arm!='raw' else uncorrected
        result = train.step_one('refit',current,uncorrected,memory.get((seed,arm)),cue,None,step,maps,link)
        saved,now,prev,first,second = result
        memory[seed,arm] = saved
        if link is None:
            out = t.kernel.predict((prev,now),step.pose,cfg,first=step.cold)
        else:
            out = old.route.predict(prev,now,maps,cfg,first,second)
        yield arm,out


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
        visual,updates,students = study[group]
        pupils,heads,constant,motion = visual
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        model,clocks = legacy[group]
        prim,initial = model(*frame)
        tracks = original.observe(prim,data,step,motion,False)
        raw,cues = observe(net,frame,visual,students,step.cold)
        paths = active.observe(raw,data,step,motion,False)
        uncorrected = raw.float().softmax(-1).half().contiguous()
        preds = {arm:[] for arm in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            for arm,vol in variants(raw,mod,uncorrected,s,states,cues,step,maps,paths[s+1],updates):
                preds[arm].append(vol)
            for i,arm in enumerate(ARMS):
                link = tracks[0] if arm=='base' else paths[s+1]
                if link is not None:
                    stats[i,s,j] = [[len(p.site),p.weight.sum()] for p in link]
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    joint.compare(cm,ARMS,name,[(k,'v312',k) for k in ('refit','raw')])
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
