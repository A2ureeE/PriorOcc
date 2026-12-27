"""Isolate arithmetic differences in motion with identical FP16 input tensors."""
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


def compare(vol,track,past):
    original = paired.move.transfer(vol,paired.move.prepare(track,'split',past).to(vol.device))
    quick = fast.sparse.transfer(vol,track,past)
    valid = original.lookup>=0
    require(torch.equal(valid,quick.lookup>=0),'Changed coordinates')
    if not len(quick.field):
        require(not len(original.field),'Expected no movement')
        return original,quick,[0,0,0.,0.]
    a = original.field[original.lookup[valid].long()]
    b = quick.field[quick.lookup[valid].long()]
    maximum = (a.float()-b.float()).abs().max().item()
    norm = (b.float().sum(-1)-1.).abs().max().item()
    require(maximum<=.0005 and norm<.001 and b.min()>=0.,'Sparse probability error')
    return original,quick,[b.numel(),int((a!=b).sum()),maximum,norm]


@torch.inference_mode()
def run(net,name,args):
    out = args.out/name
    require(not out.exists(),'Fresh paired comparison only')
    paths = [Path(m.__file__) for m in (fast,fast.fast,fast.sparse,paired)]+[Path(__file__),fast.fast.SOURCE,
                 Path('experiment_reports/v293_plans/record.json')]
    inputs = {**paired.blind.replay.provenance(name),**{str(p):digest(p) for p in paths}}
    data,images,gt,folds,models = ref.dataset(name,net)
    history = paired.hist.read(name)
    n = 6 if args.smoke else len(folds)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    cm = np.zeros((2,2,n,5,18,18),'i4')
    checks = np.zeros((2,n,2,4),'f8')
    changes = np.zeros((2,n,5),'i8')
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        if step.cold:
            states = {}
        else:
            require(folds[j]==folds[j-1],'Broken chronology')
        ready = data.geometry['gaps'][j,0]>0.
        require(ready==(str(j) in history),'Incorrect observed interval')
        if ready:
            require(history[str(j)]['token']==data.geometry['tokens'][j],'Wrong links')
            tracks = paired.hist.load(name,j,history)
            maps = route.trajectory(step.pose,200,200,torch.device('cuda'))
        view,heads = models[folds[j]]
        raw,cue = view(*x.c.frame(images,j))
        answers = []
        for s,(cfg,mod) in enumerate(heads):
            now = mod.volume(raw,cue,2)
            prev = now if step.cold else states[s]
            if ready:
                a,b,checks[s,j,0] = compare(now,tracks[0],False)
                c,d,checks[s,j,1] = compare(prev,tracks[1],True)
                first = route.predict(prev,now,maps,cfg,a,c)
                second = route.predict(prev,now,maps,cfg,b,d)
                changes[s,j] = (first!=second).sum((1,2,3)).cpu().numpy()
            else:
                first = second = t.kernel.predict((prev,now),step.pose,cfg,first=step.cold)
            answers.extend([first,second])
            states[s] = now
        cm[:,:,j] = bank.count(answers,step).reshape(2,2,5,18,18).swapaxes(0,1)
        if j%50==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    paired.write(out,data,folds,name,['reference','fast'],cm,args.smoke,inputs,start,'mixboth')
    path = out/'precision.npz'
    np.savez_compressed(path,comparisons=checks,changes=changes)
    report = dict(counts=digest(out/'counts.npz'),precision=digest(path),elements=int(checks[...,0].sum()),
                  unequal=int(checks[...,1].sum()),max_abs=float(checks[...,2].max()),
                  max_norm=float(checks[...,3].max()),changed=changes.sum((0,1)).tolist(),
                  complete_sites=2*n*640000,largest=changes.max((0,1)).tolist())
    (out/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(name,report['elements'],report['max_abs'],report['changed'],flush=True)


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
