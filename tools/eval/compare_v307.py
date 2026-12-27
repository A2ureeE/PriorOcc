"""Blind recurrent and one-extra-frame interventions on exactly one registered source."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import json
import gc
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v306 as training, memory_v307 as memory

joint,x,t,old = training.joint,training.x,training.t,training.old
digest,require,engine = joint.digest,joint.require,joint.engine
CASES = ('pair','recur','static','local','similar','support','image','reverse','wrong')
ARMS = ('base','control',*CASES,'now','both')


def files(name):
    paths = [Path(__file__),Path(memory.__file__),Path('experiment_reports/v305')/name/'record.json']
    return {**training.files(),**joint.files(name),**{str(p):digest(p) for p in paths}}


def models(net,data,groups,name):
    result = {}
    for g in set(groups):
        k = int(g) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        result[g] = training.setup(net,a,b,k)
    return result


def observe(net,frame,study,check=False):
    layer = training.tip.layer
    pupils,heads,constant,_ = study
    pack = layer.prepare(net,frame,pupils,check)
    raw = net.spatial(layer.write(pack,'constant',constant))[0]
    mat,cam = training.field.decompose(net,layer.trained.occupancy.model_defs.NoPrior(),*frame)
    wrong = training.field.trace('displaced',mat,cam,pupils['displaced'],check)
    return raw,pack.cue,wrong


def variants(a,cue,wrong,cfg,step,state,links,maps,direct,check):
    if step.cold:
        require(links is None,'A new scene cannot carry motion')
        labels = t.kernel.predict((a,a),step.pose,cfg,first=True)
        return {k:labels for k in ARMS[1:]},{k:a for k in ('raw',*CASES)},{}
    def past(b):
        return engine.sparse.transfer(b,links[1],True) if links is not None else None
    current = engine.sparse.transfer(a,links[0]) if links is not None else None
    def predict(now,prev,first,second):
        if links is None:
            return t.kernel.predict((prev,now),step.pose,cfg)
        return old.route.predict(prev,now,maps,cfg,first,second)
    b = state['raw']
    original = past(b)
    pred = {'control':predict(a,b,current,original)}
    out,checks = {'raw':a},{}
    for key in CASES:
        v = state[key]
        previous = past(v)
        pred[key] = predict(a,v,current,previous)
        src,link = (b,original) if key=='pair' else (v,previous)
        if key in ('local','static'):
            link = None
        address = direct if key=='local' else maps[0,1]
        mode = key if key in memory.MODES else ('image' if key=='wrong' else 'equal')
        hint = wrong if key=='wrong' else cue
        out[key] = memory.update(a,src,hint,address,link,mode)
        if check:
            checks[key] = memory.check(out[key],a,src,hint,address,link,mode)
        if key=='recur':
            fresh = engine.sparse.transfer(out[key],links[0]) if links is not None else None
            pred['now'] = predict(out[key],b,fresh,original)
            pred['both'] = predict(out[key],v,fresh,previous)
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
    direct = torch.arange(40000,device='cuda',dtype=torch.int32)
    errors = []
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(j==step.index and (step.cold or groups[j]==groups[j-1]),'Crossed recording')
        if step.cold:
            states,initial = [{},{}],[None,None]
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
            results,states[s],check = variants(a,cue,wrong,cfg,step,states[s],paths[s+1],maps,direct,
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
    joint.compare(cm,ARMS,name,[('control','v305','constant_latest')])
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
