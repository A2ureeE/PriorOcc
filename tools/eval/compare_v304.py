"""Reconstruct the entire observed motion separately after each channel intervention."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import gc
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v304 as train, compare_v296 as previous

layer,paired,engine = train.layer,train.old,previous.fast
digest,require,x,t = train.digest,train.require,train.x,train.t
ARMS = ('legacy','height','constant',*layer.ARMS,'reverse','shift')


def files(name,root):
    paths = [Path(__file__),Path(previous.__file__),Path(engine.fast.__file__),engine.fast.SOURCE,
             Path(engine.sparse.__file__),Path(engine.__file__),Path(engine.reference.columns.__file__)]
    for f in (range(4) if name=='train' else [-1]):
        paths.extend(root/key/str(f)/'record.json' for key in layer.ARMS)
    paths.extend(Path('experiment_reports/v299')/k/name/'record.json' for k in paired.ROUTES)
    for f in (range(4) if name=='train' else [-1]):
        paths.append(train.base.ROOT/'constant'/str(f)/'record.json')
    return {**paired.blind.replay.provenance(name),**train.files(),**{str(p):digest(p) for p in paths}}


def models(net,data,folds,name,root):
    inputs = train.files()
    result = {}
    for label in set(folds):
        f = int(label) if name=='train' else -1
        a,b = (list(range(242)),[]) if f<0 else train.fit.fits.split(data,folds,f)
        students,heads,constant = train.setup(net,a,b,f)
        weights = {k:train.read(k,f,a,b,net.signature['checkpoint'],inputs,root) for k in layer.ARMS}
        result[label] = students,heads,weights,constant
    return result


def variants(net,frame,model,study,check):
    old,clock = model
    students,heads,weights,constant = study
    old_raw,cue = old(*frame)
    yield 'legacy',old_raw,cue,clock
    data,original,swapped = layer.prepare(net,frame,students,constant,check,True)
    raw = net.spatial(original)[0]
    if check:
        require((raw-old_raw).norm()/(raw.norm()+1.e-10)<.0001,'Changed visual observation')
    yield 'height',raw,data.cue,heads
    yield 'constant',net.spatial(data.grid)[0],data.cue,heads
    for arm in ARMS[3:]:
        w = weights[arm if arm in layer.ARMS else 'joint']
        change = swapped if arm=='reverse' else None
        grid = layer.write(data,arm,w,check,change)
        if check:
            denom = data.grid.abs().sum((2,3)).clamp_min(1.)
            error = ((grid-data.grid).sum((2,3)).abs()/denom).max()
            require(error<2.e-5,'Invalid channel budget')
        yield arm,net.spatial(grid)[0],data.cue,heads


@torch.inference_mode()
def run(net,name,args):
    require(not any((args.out/k/name).exists() for k in paired.ROUTES),'Fresh result only')
    sources = files(name,args.fit)
    data,images,gt,folds,reference = paired.ref.dataset(name,net)
    study = models(net,data,folds,name,args.fit)
    n = 6 if args.smoke else len(folds)
    plan = paired.bank.prepare_eval(data,gt,list(range(len(folds))))
    histories = {k:engine.fast.History() for k in ARMS}
    cm = np.zeros((2,len(ARMS),2,n,5,18,18),'i4')
    states = {}
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'Noncausal order')
        if step.cold:
            states.clear()
        maps = None
        if data.geometry['gaps'][j,0]>0.:
            maps = paired.route.trajectory(step.pose,200,200,torch.device('cuda'))
        key = folds[j]
        draws = variants(net,x.c.frame(images,j),reference[key],study[key],step.cold)
        results = {}
        for arm,raw,cue,heads in draws:
            results[arm] = previous.score(arm,raw,cue,heads,states,histories[arm],data,step,maps)
        require(list(results)==list(ARMS),'Missing candidate')
        for i in range(2):
            labels = [v for arm in ARMS for v in results[arm][i]]
            cm[i,:,:,j] = paired.bank.count(labels,step).reshape(len(ARMS),2,5,18,18)
        del results,labels
        if j%30==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(sources==files(name,args.fit),'Inputs changed')
    for i,route in enumerate(paired.ROUTES):
        root = Path('experiment_reports/v299')/route/name
        require(digest(root/'counts.npz')==json.loads((root/'record.json').read_text())['outputs']['counts'],
                'Reference changed')
        with np.load(root/'counts.npz',allow_pickle=False) as f:
            matched = f['cm'][list(f['arms']).index('constant')][:,:n]
            diff = np.abs(cm[i,2].astype('i8')-matched).sum()//2
            require(diff/matched.sum()<1.e-5,'No recovery of the fitted control')
        paired.write(args.out/route/name,data,folds,name,ARMS,cm[i],args.smoke,sources,start,route)
        print(name,route,'constant',int(diff),flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=train.ROOT)
    p.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    model = x.backbone(args.source)
    for part in args.names:
        run(model,part,args)
        gc.collect()
        torch.cuda.empty_cache()
