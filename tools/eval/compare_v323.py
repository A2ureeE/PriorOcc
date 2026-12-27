"""Use joint ray moments to locate moving actors within native grid cells, holding all motion fractions and 3D outputs fixed."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as ref, subcell_v323 as method, compare_v307 as core

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
require,digest,engine = ref.require,ref.digest,ref.engine
ARMS = ('base',*method.MODES)


def files(name):
    paths = [Path(__file__),Path(ref.__file__),Path(method.__file__),Path(method.base.__file__),Path(method.layer.__file__),Path(core.__file__),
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


def variants(now,cue,prev,proposals,step,maps,clock,weight):
    prev = now if step.cold else prev
    if proposals is None:
        vol = t.kernel.predict((prev,now),step.pose,clock,first=step.cold)
        saved = now if step.cold else ref.state.update(now,prev,cue,maps[0,1],None)
        return {k:(vol,None) for k in method.MODES},saved
    outputs = {}
    saved = None
    for arm, pair in proposals.align(weight):
        first = engine.sparse.transfer(now,pair[0])
        second = engine.sparse.transfer(prev,pair[1],True)
        vol = old.route.predict(prev,now,maps,clock,first,second)
        if saved is None:
            saved = ref.state.update(now,prev,cue,maps[0,1],second)
        outputs[arm] = (vol,pair)
    return outputs,saved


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
    original,active = joint.Memory(),method.History()
    offsets = []
    duration = np.zeros((len(plan),4),dtype='i8')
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
        raw,cue,rays = method.observe(net,frame,visual,step.cold)
        packet = engine.reference.columns.compact(raw.float().softmax(-1).half().contiguous()).cpu().numpy()
        proposals = active.step(packet,data.geometry['prev2cur'][j],data.geometry['gaps'][j],rays)
        if proposals is not None:
            offsets.extend(active.trace)
            actors = proposals.length[np.unique(proposals.a)]
            duration[j] = len(actors),(actors>=4).sum(),(actors>=6).sum(),actors.max(initial=0)
        preds = {k:[] for k in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            if tracks[0] is not None:
                stats[0,s,j] = [[len(h.site),h.weight.sum()] for h in tracks[0]]
            now = mod.volume(raw,cue,2)
            out,saved = variants(now,cue,states.get(('prev',s)),proposals,step,maps,updates[s],motion[s])
            states['prev',s] = saved
            for arm,(vol,link) in out.items():
                index = ARMS.index(arm)
                differences[index] += (vol[0]!=out['refit'][0][0]).sum()
                preds[arm].append(vol)
                if link is not None:
                    stats[index,s,j] = [[len(h.site),h.weight.sum()] for h in link]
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
    info = dict(offsets=offsets,names=list(method.EVIDENCE),duration=duration[:n].tolist(),changed=differences.tolist(),counts=digest(root/'counts.npz'))
    (root/'tracks.json').write_text(json.dumps(info,indent=2)+'\n')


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
