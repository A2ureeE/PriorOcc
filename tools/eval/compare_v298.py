"""Replay the identical velocity experiment using event-balanced training."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v298 as fit, compare_v297 as shared

x,t,old,ref = fit.x,fit.t,fit.old,fit.ref
law,engine,digest,require = fit.law,fit.online,fit.digest,fit.require
ARMS,actions,score,finish = shared.ARMS,shared.actions,shared.score,shared.finish


def files(name,root):
    paths = [Path(__file__),Path(shared.__file__)]
    return {**shared.files(name,root),**fit.files(),**{str(p):digest(p) for p in paths}}


def models(net,data,folds,name,root):
    code = fit.files()
    result = {}
    for label in set(folds):
        fold = int(label) if name=='train' else -1
        train,hold = (list(range(242)),[]) if fold==-1 else fit.fit.fits.split(data,folds,fold)
        view,heads = fit.setup(net,train,hold,fold)
        weights = {arm:fit.read(arm,fold,train,hold,net.signature['checkpoint'],code,root)
                   for arm in law.ARMS}
        result[label] = view,heads,weights
    return result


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
                now_tracks = actions(links[0],features[0],packet,weights,s)
                past_tracks = actions(links[1],features[1],prev_packet,weights,s)
                for k,key in enumerate(ARMS):
                    u,v = now_tracks[key],past_tracks[key]
                    stats[k,s,j] = [[len(h.site),h.weight.sum()] for h in (u,v)]
                    first = engine.sparse.transfer(a,u)
                    second = engine.sparse.transfer(b,v,True)
                    predictions[k].append(old.route.predict(b,a,maps,cfg,first,second))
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
