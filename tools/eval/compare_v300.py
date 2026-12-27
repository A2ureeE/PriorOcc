"""Test the hypothesis that a tracked object can stop at its latest position."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import sys
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v298 as trial, registration_v300 as triad

shared,fit,ref,t,x,old = trial.shared,trial.fit,trial.ref,trial.t,trial.x,trial.old
require,digest,engine,law = trial.require,trial.digest,trial.engine,trial.law
models,score,finish = trial.models,trial.score,trial.finish
ARMS = ('base','geometry','learned','latest','staged','semantic','park','registered','forecast','core')


def files(name,root):
    deps = [Path(__file__),Path(trial.__file__),Path(triad.__file__)]
    return {**trial.files(name,root),**{str(p):digest(p) for p in deps}}


def variants(track,features,packet,weights,seed):
    motion = shared.resolve(track,features,weights['motion'][seed],'motion')
    semantic = shared.resolve(track,features,weights['semantic'][seed],'semantic')
    return dict(base=track,geometry=shared.enlarge(track,packet),
                learned=shared.enlarge(motion,packet),semantic=shared.enlarge(semantic,packet))


def evaluate(a,b,maps,cfg,now,past,check):
    outputs = {}
    size = {}
    first = {k:engine.sparse.transfer(a,track) for k,track in now.items()}
    second = {k:engine.sparse.transfer(b,track,True) for k,track in past.items()}
    for name,here,oldkey in [('base','base','base'),('geometry','geometry','geometry'),
                            ('learned','learned','learned'),('latest','learned','geometry'),
                            ('semantic','semantic','semantic'),('park','geometry','geometry'),
                            ('registered','geometry','geometry'),('forecast','learned','learned'),
                            ('core','base','base')]:
        history = second[oldkey]
        before = past[oldkey]
        fraction = before.weight
        if name in ('park','registered','forecast','core'):
            if name=='park':
                fraction = np.zeros_like(fraction)
            motion = triad.register(before,np.ones(len(before.site)),fraction)
            history = triad.move.transfer(b,motion.to(b.device))
        outputs[name] = old.route.predict(b,a,maps,cfg,first[here],history)
        size[name] = [[len(now[here].site),now[here].weight.sum()],[len(before.site),fraction.sum()]]
    # Diagnostic only: keep the geometric current alignment for present output
    # while past-to-future transport remains the fully learned alternative.
    outputs['staged'] = torch.cat([outputs['geometry'][:1],outputs['learned'][1:]])
    size['staged'] = size['learned']
    if check:
        for k in ('latest','staged'):
            require(torch.equal(outputs[k][0],outputs['geometry'][0]),'Future affected current')
        # Different assignment of halo donors must not be mistaken for a change
        # in stopping probability; within the geometric pair donors are identical.
        require(torch.equal(outputs['park'][0],outputs['registered'][0]),'Changed current measurement')
    return outputs,size


@torch.inference_mode()
def run(net,name,args):
    start = monotonic()
    root = args.out/name
    require(not root.exists(),'Fresh evaluation required')
    sources = files(name,args.fit)
    data,images,gt,folds,_ = ref.dataset(name,net)
    study = models(net,data,folds,name,args.fit)
    history = old.hist.read(name)
    n = 6 if args.smoke else len(folds)
    plan = old.bank.prepare_eval(data,gt,list(range(len(folds))))
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((len(ARMS),2,n,2,2),'f8')
    events = np.zeros((len(ARMS),2,len(set(data.scenes)),4,18,18,18),'i8')
    for j,step in enumerate(plan[:n]):
        require(j==step.index and (step.cold or folds[j]==folds[j-1]),'Noncausal episode')
        if step.cold:
            previous = last = prev_packet = None
        view,heads,weights = study[folds[j]]
        raw,cue = view(*x.c.frame(images,j))
        packet = engine.reference.columns.compact(raw.float().softmax(-1).half().contiguous()).cpu().numpy()
        obs = law.observation(packet,cue.cpu().numpy())
        now = [mod.volume(raw,cue,2) for _,mod in heads]
        ready = data.geometry['gaps'][j,0]>0.
        require(ready==(str(j) in history),'Trajectory support changed')
        if ready:
            require(history[str(j)]['token']==data.geometry['tokens'][j],'Bad history')
            links = old.hist.load(name,j,history)
            features = fit.descriptors(links,obs,last,data.geometry,j)
            maps = old.route.trajectory(step.pose,200,200,now[0].device)
        predictions = [[] for _ in ARMS]
        for s,(cfg,_) in enumerate(heads):
            a,b = now[s],now[s] if step.cold else previous[s]
            if not ready:
                y = t.kernel.predict((b,a),step.pose,cfg,first=step.cold)
                for group in predictions:
                    group.append(y)
            else:
                u = variants(links[0],features[0],packet,weights,s)
                v = variants(links[1],features[1],prev_packet,weights,s)
                output,activity = evaluate(a,b,maps,cfg,u,v,j%10==0)
                for k,key in enumerate(ARMS):
                    predictions[k].append(output[key])
                    stats[k,s,j] = activity[key]
                del output
        cm[:,:,j],changes = score(predictions,data,gt,step)
        events[:,:,sorted(set(data.scenes)).index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([y for p in predictions for y in p],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),flush=True)
        previous,last,prev_packet = now,obs,packet
        del predictions
    require(files(name,args.fit)==sources,'Inputs changed')
    finish(root,data,folds,name,ARMS,cm,events,stats,args.smoke,sources,start)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=fit.ROOT)
    p.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    model = x.backbone(args.source)
    for part in args.names:
        run(model,part,args)
        gc.collect()
        torch.cuda.empty_cache()
