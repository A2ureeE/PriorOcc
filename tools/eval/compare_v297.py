"""Compare movement fractions with a common chronology and fixed heads."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v297 as fit, enlarge_v295 as edges

x,t,old,ref = fit.x,fit.t,fit.old,fit.ref
law,engine,digest,require = fit.law,fit.online,fit.digest,fit.require
ARMS = ('base',*law.ARMS,'shift','geometry','expand')


def files(name,root):
    paths = [Path(__file__),Path(fit.__file__),Path(edges.__file__),engine.fast.SOURCE]
    paths += [Path(m.__file__) for m in (engine.fast,engine.sparse)]
    for fold in (range(4) if name=='train' else [-1]):
        for key in law.ARMS:
            paths.append(root/key/str(fold)/'record.json')
    return {**old.blind.replay.provenance(name),**fit.files(),**{str(p):digest(p) for p in paths}}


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


def resolve(track,features,w,arm):
    a = features[:,law.ARMS[arm]]
    factor = np.exp(np.clip(a@w,-12.,12.))
    r = track.weight
    return track._replace(weight=np.clip(r*factor/((1.-r)+r*factor),0.,1.))


def enlarge(track,packet):
    to,idx = edges.candidates(track.site,packet[:,:,0].reshape(-1)!=0)
    return edges.append(track,to,idx,track.weight[idx])


def actions(track,features,packet,weights,seed):
    out = dict(base=track,geometry=enlarge(track,packet))
    for name,p in weights.items():
        out[name] = resolve(track,features,p[seed],name)
    out['shift'] = resolve(track,features,weights['semantic'][seed],'wrong')
    out['expand'] = enlarge(out['semantic'],packet)
    return out


def score(all_predictions,data,gt,step):
    """Use actual future poses exclusively for reporting overlapping positions."""
    predictions = [v for group in all_predictions for v in group]
    require(all(p.shape==(5,200,200,16) and p.dtype==torch.uint8 for p in predictions),'Missing labels')
    where = step.visible.to(predictions[0].device)
    detected = torch.stack([v.flatten()[where.long()] for v in predictions]).cpu().numpy()
    require(detected.max()<18,'Uninitialized labels')
    joint = step.truth[None]+detected
    counts = np.stack([np.bincount(z,minlength=5*324).reshape(5,18,18) for z in joint])
    out = np.zeros((len(predictions),4,18,18,18),'i4')
    j = step.index
    if j in data.anchors:
        i = data.ids[j]
        y,mask = gt[0][i].numpy(),gt[1][i].numpy()
        src = np.where(mask&(y<18),y,255).astype('u1')
        pose = np.eye(4)
        index = step.visible.numpy()
        for k in range(1,5):
            pose = data.geometry['prev2cur'][j+k,1]@pose
            first = ref.fc.warp(src,ref.fc.planar(pose),fill=255).ravel()
            lo,hi = index.searchsorted([k*640000,(k+1)*640000])
            code = first[index[lo:hi]-k*640000].astype('i4')
            good = code<18
            pair = code[good]*324+step.truth[lo:hi][good]-k*324
            for u,p in enumerate(detected[:,lo:hi][:,good]):
                out[u,k-1] = np.bincount(pair+p,minlength=5832).reshape(18,18,18)
    return counts.reshape(-1,2,5,18,18),out.reshape(-1,2,4,18,18,18)


def finish(root,data,folds,name,arms,cm,events,stats,smoke,inputs,start):
    old.write(root,data,folds,name,arms,cm,smoke,inputs,start,'mixboth')
    np.savez_compressed(root/'events.npz',cm=events,arms=arms,activity=stats,scenes=sorted(set(data.scenes)))
    rec = root/'record.json'
    meta = json.loads(rec.read_text())
    meta['outputs']['events'] = digest(root/'events.npz')
    rec.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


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
