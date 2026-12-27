"""One nonrecursive expansion of the v28.5 strong-support trajectories."""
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


from tools.eval import enlarge_v295 as spatial
ARMS = spatial.ARMS


def inputs(name):
    files = [Path(m.__file__) for m in (spatial,fast,fast.fast,fast.reference.columns,fast.sparse,paired)]
    files += [Path(__file__),fast.fast.SOURCE]
    return {**paired.blind.replay.provenance(name),**{str(p):digest(p) for p in files}}


def evaluate(volumes,previous,step,heads,tracks):
    batch = []
    maps = route.trajectory(step.pose,200,200,volumes[0].device) if tracks else None
    for s,(cfg,_) in enumerate(heads):
        now,prev = volumes[s],previous[s]
        if maps is None:
            base = t.kernel.predict((prev,now),step.pose,cfg,first=step.cold)
            batch.extend([base]*len(ARMS))
        else:
            for k in ARMS:
                a = fast.sparse.transfer(now,tracks[0][k])
                b = fast.sparse.transfer(prev,tracks[1][k],True)
                batch.append(route.predict(prev,now,maps,cfg,a,b))
    return bank.count(batch,step).reshape(2,len(ARMS),5,18,18).swapaxes(0,1)


@torch.inference_mode()
def run(net,name,args):
    out = args.out/name
    require(not out.exists(),'Fresh comparison only')
    sources = inputs(name)
    data,images,gt,folds,models = ref.dataset(name,net)
    history = paired.hist.read(name)
    n = 6 if args.smoke else len(folds)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((n,2,len(ARMS),2),'f8')
    last = previous = None
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(j==step.index and (step.cold or folds[j]==folds[j-1]),'Bad interval')
        if step.cold:
            last = previous = None
        view,heads = models[folds[j]]
        raw,cue = view(*x.c.frame(images,j))
        packet = fast.reference.columns.compact(raw.float().softmax(-1).half().contiguous())
        now = [mod.volume(raw,cue,2) for cfg,mod in heads]
        source = (packet.cpu().numpy(),cue.cpu().numpy())
        ready = data.geometry['gaps'][j,0]>0.
        require(ready==(str(j) in history),'Wrong temporal support')
        tracks = None
        if ready:
            require(history[str(j)]['token']==data.geometry['tokens'][j] and last is not None,'Bad frame')
            links = paired.hist.load(name,j,history)
            tracks = [spatial.build(link,*frame) for link,frame in zip(links,(source,last))]
            for m,changes in enumerate(tracks):
                stats[j,m] = [[len(changes[k].site),changes[k].weight.sum()] for k in ARMS]
        cm[:,:,j] = evaluate(now,now if step.cold else previous,step,heads,tracks)
        previous,last = now,source
        if j%40==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(inputs(name)==sources,'Changed evidence')
    paired.write(out,data,folds,name,ARMS,cm,args.smoke,sources,start,'mixboth')
    report = dict(counts=digest(out/'counts.npz'),arms=ARMS,observed=int((stats[:,0,0,0]>0).sum()),
                  columns=stats[:,:,:,0].sum(0).astype(int).tolist(),fraction_sum=stats[:,:,:,1].sum(0).tolist())
    (out/'support.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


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
