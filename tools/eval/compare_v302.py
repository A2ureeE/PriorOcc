"""Blind full-volume replay. Every camera query precedes the occupancy score."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import dense_v302 as dense, fit_v301 as training, compare_v291 as history
from tools.eval import stream_v293 as engine

x,t,field,ref = history.x,history.t,history.field,history.ref
require,digest,v = history.require,history.digest,training.v
ARMS = ('legacy','height','coarse','old','offset','range','flat','displaced','teacher','roll',
        'remove','flip','tail','tail_wrong')


def files(name):
    paths = [Path(__file__),Path(dense.__file__),Path(history.__file__),
             Path(engine.fast.__file__),Path(engine.sparse.__file__),engine.fast.SOURCE]
    paths += [Path('experiment_reports/v291/mixboth')/name/'record.json']
    for k in (range(4) if name=='train' else (-1,)):
        paths.extend(training.ROOT/arm/str(k)/'record.json' for arm in v.KINDS)
    return {**history.inputs(name,['legacy','height']),**training.files(),
            **{str(p):digest(p) for p in paths}}


def parameters(fold,train,hold,code):
    old = training.base.open_model('height',fold,train,hold)
    students = {k:training.read(k,fold,train,hold,code) for k in v.KINDS}
    return dict(old=old,**students)


def subjects(net,data,groups,name,models):
    heads = history.readouts(data,groups,name,models,['legacy','height'])
    code = training.files()
    result = {}
    for f in set(groups):
        k = int(f) if name=='train' else -1
        train,hold = (list(range(242)),[]) if k<0 else training.base.split(data,groups,k)
        result[f] = parameters(k,train,hold,code),heads[f]
    return result


def coords(k,e,camera,factor):
    xyz = v.rays.centers(factor,camera.p.device)
    pos = v.coordinates(xyz,k,e,camera.p)
    return pos,dense.pack(pos)


def field_values(students,cam,key):
    lookup = {'remove':'offset','flip':'offset','coarse':'offset','tail':'offset','tail_wrong':'displaced'}
    mode = key if key in ('old','remove','flip') else 'normal'
    return dense.variables(students[lookup.get(key,key)],cam.image,cam.direction,mode)


def variants(mat,cam,k,e,students,checks,inspect):
    yield 'legacy',mat.field,2
    height = field.trace('height',mat,cam,students['old'],inspect)
    yield 'height',height,2
    norm = height[:,:17].float().square().sum(1)
    for factor,arms in ((2,['coarse']),(1,ARMS[3:])):
        pos,layout = coords(k,e,cam,factor)
        parent = norm if factor==2 else norm[x.tr.compact(torch.arange(640000,device=norm.device),2)]
        shared = layout.active*parent
        for arm in arms:
            values = field_values(students,cam,arm)
            if inspect and arm in ('offset','coarse','old','flip'):
                error = dense.validate(layout,pos,values)
                checks.append(dict(arm=arm,error=error,n=len(pos.cell),
                                   active=int(layout.active.sum()),common=int((shared>0).sum())))
            strength = layout.depth_mass if arm in ('tail','tail_wrong') else shared
            yield arm,dense.evidence(dense.logits(values,layout),strength),factor
        del pos,layout


def readout(raw,prior,factor,heads,key,step,states,links,maps):
    result = []
    for s,(cfg,mod) in enumerate(heads):
        a = mod.volume(raw,prior,factor)
        b = a if step.cold else states[key,s]
        if links is None:
            labels = t.kernel.predict((b,a),step.pose,cfg,first=step.cold)
        else:
            u = engine.sparse.transfer(a,links[0])
            w = engine.sparse.transfer(b,links[1],True)
            labels = history.route.predict(b,a,maps,cfg,u,w)
        result.append(labels)
        states[key,s] = a
    return result


def tracks(name,data,j,step,table):
    ok = data.geometry['gaps'][j,0]>0.
    require(ok==(str(j) in table),'Noncausal history')
    if not ok:
        return None,None
    require(table[str(j)]['token']==data.geometry['tokens'][j],'Mismatched history')
    return history.hist.load(name,j,table),history.route.trajectory(step.pose,200,200,torch.device('cuda'))


@torch.inference_mode()
def run(net,name,args):
    out = args.out/name
    require(not out.exists(),'New trial only')
    inputs = files(name)
    data,images,gt,groups,models = ref.dataset(name,net)
    study = subjects(net,data,groups,name,models)
    table = history.hist.read(name)
    plan = history.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    checks = []
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(j==step.index and (step.cold or groups[j]==groups[j-1]),'Unexpected transition')
        if step.cold:
            states = {}
        g = groups[j]
        view = models[g][0]
        students,heads = study[g]
        image,k,e = x.c.frame(images,j)
        mat,cam = field.decompose(net,view.prior,image,k,e)
        links,maps = tracks(name,data,j,step,table)
        raw = net.spatial(field.visual.distribute(mat,'blind'))[0]
        pred = {}
        for arm,cue,factor in variants(mat,cam,k,e,students,checks,step.cold):
            clock = heads['legacy' if arm=='legacy' else 'height']
            pred[arm] = readout(raw,cue,factor,clock,arm,step,states,links,maps)
        require(list(pred)==list(ARMS),'Unexpected model order')
        cm[:,:,j] = history.bank.count([p for arm in ARMS for p in pred[arm]],step).reshape(len(ARMS),2,5,18,18)
        del pred
        if j%30==0:
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    prev = Path('experiment_reports/v291/mixboth')/name
    require(digest(prev/'counts.npz')==json.loads((prev/'record.json').read_text())['outputs']['counts'],
            'Changed readout baseline')
    with np.load(prev/'counts.npz',allow_pickle=False) as f:
        old = f['cm'][list(f['arms']).index('height')][:,:n]
        difference = int(np.abs(cm[1].astype('i8')-old).sum()//2)
        require(difference/old.sum()<1.e-5,'Missing baseline')
    require(inputs==files(name),'Training input changed')
    history.write(out,data,groups,name,ARMS,cm,args.smoke,inputs,start,'mixboth')
    meta = dict(verification=checks,difference=difference,counts=digest(out/'counts.npz'))
    (out/'layout.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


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
