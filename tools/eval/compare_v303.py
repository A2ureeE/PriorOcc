"""Re-evaluate all native sites after refitting the readout to each observation."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v303 as train

run,x,field = train.run,train.x,train.field
history,require,digest = run.history,run.require,run.digest
ARMS = ('legacy','height',*train.ARMS,'remove','flip')


def files(name):
    paths = [Path(__file__),Path('experiment_reports/v302')/name/'record.json']
    for f in (range(4) if name=='train' else (-1,)):
        paths.extend(train.ROOT/k/str(f)/'record.json' for k in train.ARMS)
    return {**run.files(name),**train.files(),**{str(p):digest(p) for p in paths}}


def subjects(net,data,groups,name,models):
    result = run.subjects(net,data,groups,name,models)
    inputs = train.files()
    for j,(students,records) in result.items():
        fold = int(j) if name=='train' else -1
        a,b = (list(range(242)),[]) if fold<0 else train.ref.fits.split(data,groups,fold)
        for arm in train.ARMS:
            records[arm] = train.read(arm,fold,a,b,net.signature['checkpoint'],inputs)
    return result


@torch.inference_mode()
def evaluate(net,name,args):
    out = args.out/name
    require(not out.exists(),'Fresh replay only')
    sources = files(name)
    data,images,gt,groups,models = run.ref.dataset(name,net)
    study = subjects(net,data,groups,name,models)
    table = history.hist.read(name)
    plan = history.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    checks = []
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Crossed sessions')
        if step.cold:
            states = {}
        g = groups[j]
        view = models[g][0]
        students,heads = study[g]
        image,k,e = x.c.frame(images,j)
        mat,cam = field.decompose(net,view.prior,image,k,e)
        links,maps = run.tracks(name,data,j,step,table)
        raw = net.spatial(field.visual.distribute(mat,'blind'))[0]
        pred = {}
        for arm,cue,factor in run.variants(mat,cam,k,e,students,checks,step.cold):
            if arm in ARMS:
                clock = heads['offset' if arm in ('remove','flip') else arm]
                pred[arm] = run.readout(raw,cue,factor,clock,arm,step,states,links,maps)
        require(set(pred)==set(ARMS),'Unknown arm')
        cm[:,:,j] = history.bank.count([p for arm in ARMS for p in pred[arm]],step).reshape(len(ARMS),2,5,18,18)
        del pred
        if j%30==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    reference = Path('experiment_reports/v302')/name
    require(digest(reference/'counts.npz')==json.loads((reference/'record.json').read_text())['outputs']['counts'],
            'Changed reference')
    with np.load(reference/'counts.npz',allow_pickle=False) as f:
        old = f['cm'][list(f['arms']).index('height')][:,:n]
        diff = int(np.abs(cm[1].astype('i8')-old).sum()//2)
        require(diff/old.sum()<1.e-5,'Reference mismatch')
    require(sources==files(name),'Changed weights during replay')
    history.write(out,data,groups,name,ARMS,cm,args.smoke,sources,start,'mixboth')
    data = dict(verification=checks,difference=diff,counts=digest(out/'counts.npz'))
    (out/'layout.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    model = x.backbone(args.source)
    for part in args.names:
        evaluate(model,part,args)
        gc.collect()
        torch.cuda.empty_cache()
