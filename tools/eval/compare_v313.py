"""Compare semantic state renewal with memory of the full previous distribution."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import json
import gc
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v306 as training, memory_v307 as memory, compare_v307 as previous, confirm_v311 as instant, retain_v313 as method

joint,x,t,old = training.joint,training.x,training.t,training.old
digest,require,engine = joint.digest,joint.require,joint.engine
CASES = ('delayed',*method.MODES,'wrong')
ARMS = ('base','recur','class_mass',*CASES)


def files(name):
    paths = [Path(__file__),Path(method.__file__),Path(previous.__file__),Path(instant.__file__),Path('experiment_reports/v311')/name/'record.json']
    return {**previous.files(name),**{str(p):digest(p) for p in paths}}


models,observe = previous.models,previous.observe


def variants(a,cue,wrong,cfg,step,state,links,maps,check):
    if step.cold:
        require(links is None,'A new scene cannot carry motion')
        labels = t.kernel.predict((a,a),step.pose,cfg,first=True)
        return {k:labels for k in ARMS[1:]},{k:a for k in ('recur',*CASES)},{}
    def past(b):
        return engine.sparse.transfer(b,links[1],True) if links is not None else None
    def predict(now,prev,second):
        if links is None:
            return t.kernel.predict((prev,now),step.pose,cfg)
        first = engine.sparse.transfer(now,links[0])
        return old.route.predict(prev,now,maps,cfg,first,second)
    b = state['recur']
    hist = past(b)
    mixed = memory.update(a,b,cue,maps[0,1],hist)
    base = instant.blend(a,mixed,cue,'class_mass')
    pred = {'recur':predict(a,b,hist),'class_mass':predict(base,b,hist)}
    out,checks = {'recur':mixed},{}
    for key in CASES:
        prev = state[key]
        second = past(prev)
        hint = wrong if key=='wrong' else cue
        mode = {'wrong':'image','delayed':'mass'}.get(key,key)
        new = method.update(a,prev,hint,maps[0,1],second,mode)
        if check:
            checks[key] = method.check(new,a,prev,hint,maps[0,1],second,mode)
        out[key] = new
        pred[key] = predict(a if key=='delayed' else new,prev,second)
    return pred,out,checks


@torch.inference_mode()
def run(net,name,args):
    root = args.out/name
    require(not root.exists(),'Fresh measurement only')
    sources = files(name)
    data,images,gt,groups,legacy = joint.temporal.ref.dataset(name,net)
    study = models(net,data,groups,name)
    plan = old.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((len(ARMS),2,n,2,2),'f8')
    scenes = sorted(set(data.scenes))
    events = np.zeros((len(ARMS),2,len(scenes),4,18,18,18),'i8')
    original,active = joint.Memory(),joint.Memory()
    errors = []
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(j==step.index and (step.cold or groups[j]==groups[j-1]),'Crossed recording')
        if step.cold:
            states,initial = [None,None],[None,None]
        group = groups[j]
        pupils,heads,constant,motion = study[group]
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        preds = {k:[] for k in ARMS}
        model,clocks = legacy[group]
        prim,first_hint = model(*frame)
        tracks = original.observe(prim,data,step,motion,False)
        raw,cue,wrong = observe(net,frame,study[group],step.cold)
        paths = active.observe(raw,data,step,motion,False)
        for s,(cfg,mod) in enumerate(heads):
            base = clocks[s][1].volume(prim,first_hint,2)
            p = joint.predict(base,base if step.cold else initial[s],maps,step,clocks[s][0],tracks[0])
            initial[s] = base
            preds['base'].append(p)
            a = mod.volume(raw,cue,2)
            results,states[s],check = variants(a,cue,wrong,cfg,step,states[s],paths[s+1],maps,
                                               j%40==2 or (args.smoke and not step.cold))
            if check:
                errors.append(dict(frame=j,seed=s,**check))
            for key in ARMS[1:]:
                preds[key].append(results[key])
            for i,key in enumerate(ARMS):
                pair = tracks[0] if key=='base' else paths[s+1]
                if pair is not None:
                    stats[i,s,j] = [[len(row.site),row.weight.sum()] for row in pair]
            del results
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    joint.compare(cm,ARMS,name,[(k,'v311',k) for k in ('class_mass','recur')])
    require(sources==files(name) and errors,'Changed source or missing checks')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)
    (root/'state.json').write_text(json.dumps(dict(checks=errors,counts=digest(root/'counts.npz')),
                                             indent=2,allow_nan=False)+'\n')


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
