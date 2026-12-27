"""Compete all transported world and ego-relative hypotheses on the complete grid."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as train, decode_v312 as fast

x,t,joint,old,law = train.x,train.t,train.joint,train.old,train.law
require,digest = train.require,train.digest
ARMS = ('base','recur',*law.ARMS,'delete','shift')


def files(name):
    paths = [Path(__file__),Path(fast.__file__),Path(train.__file__),Path('experiment_reports/v307')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(train.ROOT/k/str(fold)/'record.json' for k in law.ARMS)
    return {**joint.files(name),**train.files(),**{str(p):digest(p) for p in paths}}


def setup(net,data,groups,name):
    inputs = train.files()
    result = {}
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        updates = {}
        for arm in law.ARMS:
            models = train.read(arm,k,a,b,net.signature['checkpoint'],inputs)
            updates[arm] = [(t.kernel.prepare(m) if arm in law.LEGACY else fast.prepare(m),m) for m in models]
        result[i] = train.setup(net,a,b,k),updates
    return result


def observe(net,frame,visual,check):
    raw,cues = train.base.observe(net,frame,visual,check)
    field = train.field
    mat,cam = field.decompose(net,train.channel.layer.channels.trained.occupancy.model_defs.NoPrior(),*frame)
    cues['shift'] = field.trace('height_wrong',mat,cam,visual[0]['height'],check)
    cues['delete'] = torch.zeros_like(cues['height'])
    return raw,cues


def variants(actual,raw,seed,memory,cues,step,maps,link,baseline,updates,checks,verify):
    for key,now in [('refit',actual),('raw',raw)]:
        saved,prev,first,second = train.packet(now,memory.get((seed,key)),cues['height'],step,maps,link)
        memory[seed,key] = saved
        def former(cfg):
            if link is None:
                return t.kernel.predict((prev,now),step.pose,cfg,first=step.cold)
            return old.route.predict(prev,now,maps,cfg,first,second)
        if key=='refit':
            yield 'recur',former(baseline)
        yield key,former(updates[key][seed][0])
        if key=='raw':
            for arm in ARMS[4:]:
                target = arm if arm in law.ARMS else 'semantic'
                coeff,model = updates[target][seed]
                cue = cues[law.SOURCES.get(arm,arm if arm in ('shift','delete') else 'height')]
                labels = fast.predict(now,prev,maps,first,second,cue,coeff,step.cold)
                if verify:
                    row = fast.verify(labels,now,prev,maps,first,second,cue,model,step.cold)
                    checks.append(dict(index=step.index,seed=seed,arm=arm,**row))
                yield arm,labels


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
    checks = []
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        group = groups[j]
        visual,updates = study[group]
        pupils,heads,constant,motion = visual
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        model,clocks = legacy[group]
        prim,initial = model(*frame)
        tracks = original.observe(prim,data,step,motion,False)
        raw,cues = observe(net,frame,visual,step.cold)
        paths = active.observe(raw,data,step,motion,False)
        uncorrected = raw.float().softmax(-1).half().contiguous()
        preds = {arm:[] for arm in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            b = mod.volume(raw,cues['height'],2)
            check = j%40==2 or j<=2 or args.smoke
            for arm,vol in variants(b,uncorrected,s,states,cues,step,maps,paths[s+1],cfg,updates,checks,check):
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
    joint.compare(cm,ARMS,name,[('recur','v307','recur')])
    require(sources==files(name) and checks,'Changed source or missing checks')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)
    (root/'decisions.json').write_text(json.dumps(dict(checks=checks,counts=digest(root/'counts.npz')),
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
