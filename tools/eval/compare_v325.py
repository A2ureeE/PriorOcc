"""Use continuous, optionally image-guided alignment to update recurrent observations."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as ref, interpolate_v325 as method, compare_v307 as core

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
require,digest,engine = ref.require,ref.digest,ref.engine
ARMS = ('base','refit',*method.MODES)


def files(name):
    paths = [Path(__file__),Path(ref.__file__),Path(method.__file__),Path(core.__file__),
             Path('experiment_reports/v312')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.append(ref.ROOT/'refit'/str(fold)/'record.json')
    return {**joint.files(name),**ref.files(),**{str(p):digest(p) for p in paths}}


def setup(net,data,groups,name):
    result = {}
    prior = ref.files()
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        models = ref.read('refit',k,a,b,net.signature['checkpoint'],prior)
        result[i] = ref.setup(net,a,b,k),[t.kernel.prepare(h) for h in models]
    return result


def variants(now,cue,wrong,states,step,maps,table,clock,links,seed,checks):
    first = None if links is None else engine.sparse.transfer(now,links[0])
    for arm in ARMS[1:]:
        hist = now if step.cold else states[arm,seed]
        second = None if links is None else engine.sparse.transfer(hist,links[1],True)
        if links is None:
            pred = t.kernel.predict((hist,now),step.pose,clock,first=step.cold)
        else:
            pred = old.route.predict(hist,now,maps,clock,first,second)
        if step.cold:
            saved = now
        elif arm=='refit':
            saved = ref.state.update(now,hist,cue,maps[0,1],second)
        else:
            source = wrong if arm.startswith('wrong') else cue
            saved = method.update(arm,now,hist,source,table,second)
            if step.index in (1,2,3) or step.index%47==0:
                n,err = method.check(arm,saved,now,hist,source,table,second)
                checks.append(dict(seed=seed,index=step.index,arm=arm,sites=n,err=err))
        states[arm,seed] = saved
        yield arm,pred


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
        raw,cue,wrong = core.observe(net,frame,visual,step.cold)
        paths = active.observe(raw,data,step,motion,False)
        table = None if step.cold else method.addresses(step.pose,maps[0,1])
        preds = {k:[] for k in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            now = mod.volume(raw,cue,2)
            for arm,labels in variants(now,cue,wrong,states,step,maps,table,updates[s],paths[s+1],s,checks):
                preds[arm].append(labels)
            for i,arm in enumerate(ARMS):
                link = tracks[0] if arm=='base' else paths[s+1]
                if link is not None:
                    stats[i,s,j] = [[len(h.site),h.weight.sum()] for h in link]
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    require(checks and len({row['arm'] for row in checks})==len(method.MODES),'Checks missing')
    np.testing.assert_allclose(stats[1:],np.broadcast_to(stats[1],stats[1:].shape),rtol=0.,atol=0.)
    joint.compare(cm,ARMS,name,[('refit','v312','refit')])
    require(sources==files(name),'Changed sources')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)
    info = dict(checks=checks,counts=digest(root/'counts.npz'))
    (root/'align.json').write_text(json.dumps(info,indent=2)+'\n')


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
