"""Replay fixed 3D observations and actor links with independent causal ego forecasts."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as ref, coordinate_v328 as method, compare_v307 as core

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
require,digest,engine = ref.require,ref.digest,ref.engine
ARMS = ('base',*method.MODES)


def files(name):
    paths = [Path(__file__),Path(ref.__file__),Path(method.__file__),Path(core.__file__),
             Path(method.legacy.__file__),Path(method.ego.__file__),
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
    differences = torch.zeros(len(ARMS),device='cuda',dtype=torch.long)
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
        raw,cue,_ = core.observe(net,frame,visual,step.cold)
        links = active.observe(raw,data,step,motion,False)
        forecasts = {'refit':maps}
        if links[0] is not None:
            d,g = data.geometry['prev2cur'][j],data.geometry['gaps'][j]
            fitted = method.pose(d,g,'refit')
            np.testing.assert_array_equal(fitted.forecast,step.pose.forecast)
            for arm in method.MODES[1:]:
                forecasts[arm] = old.route.trajectory(method.pose(d,g,arm),200,200,torch.device('cuda'))
        preds = {k:[] for k in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            if tracks[0] is not None:
                stats[0,s,j] = [[len(h.site),h.weight.sum()] for h in tracks[0]]
            now = mod.volume(raw,cue,2)
            link = links[s+1]
            saved,prev,first,second = ref.packet(now,states.get(('prev',s)),cue,step,maps,link)
            states['prev',s] = saved
            if link is None:
                cold = t.kernel.predict((prev,now),step.pose,updates[s],first=step.cold)
            for arm in method.MODES:
                index = ARMS.index(arm)
                if link is not None:
                    vol = old.route.predict(prev,now,forecasts[arm],updates[s],first,second)
                    stats[index,s,j] = [[len(h.site),h.weight.sum()] for h in link]
                else:
                    vol = cold
                preds[arm].append(vol)
                differences[index] += (vol[0]!=preds['refit'][-1][0]).sum()
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    require(not differences.any(),'Current volume changed despite fixed registration')
    np.testing.assert_allclose(stats[1:],np.broadcast_to(stats[1],stats[1:].shape),rtol=0.,atol=0.)
    joint.compare(cm,ARMS,name,[('refit','v312','refit')])
    require(sources==files(name),'Changed sources')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)
    info = dict(changed=differences.tolist(),counts=digest(root/'counts.npz'))
    (root/'pose.json').write_text(json.dumps(info,indent=2)+'\n')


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
