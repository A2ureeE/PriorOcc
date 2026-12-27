"""Re-open the motion candidate set *after* single-frame semantic calibration.

Training-observation export for the comparison of geometric and semantic
motion. No past or future image enters a snapshot. No camera-mask lookup
and no ground truth in the inference loop.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import dev_v270 as development, cross_v267 as split
control,x,digest,require = split.control,split.x,split.digest,split.require
t = x.t
WORK = Path('work_dirs/v279_observe')
OUT = Path('experiment_reports/v279_observe')
CUES = ('raw','bias','aligned','shift')
MOBILE = tuple(x.o.MOVABLE)


def artifact(fold):
    if fold==-1:
        return Path('experiment_reports/v270/blind-original-center/results.json')
    return Path('experiment_reports/v264/blind-original-pyramid')/str(fold)/'record.json'


def files(name):
    paths = [Path(m.__file__) for m in [split,control,control.visual,x.v,x.tr,x.t.space,development]]
    paths += [Path(__file__),t.cache.REPORT,t.cache.table.ROOT/'geometry.json']
    if name=='train':
        paths += [split.fitted.OUT/'summary.json']+[artifact(k) for k in range(4)]
    else:
        paths += [development.classifier.OUT,development.features.OUT,artifact(-1)]
    return {str(p):digest(p) for p in paths}


def read(name,out=OUT):
    report = json.loads((out/(name+'.json')).read_text())
    require(report['files']==files(name) and report['arms']==list(CUES),'Changed inputs')
    return report['frames']


def load(name,frame,records,work=WORK):
    path = work/name/f'{frame}.npz'
    require(records[frame]['sha']==digest(path),'Incompatible observation')
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def setup(name,model):
    if name=='train':
        data,_ = x.f.labels.open_train()
        folds = x.outer.grouping(data)
        data = control.prev.select(data,'pyramid')
    else:
        geometry,fpn = t.cache.load(name)
        folds = np.full(len(fpn),-1,np.int64)
        data = development.features.attach(SimpleNamespace(name=name,geometry=geometry,features=fpn))
    cases = {}
    for fold in sorted(set(int(j) for j in folds)):
        path = artifact(fold)
        rec = json.loads(path.read_text())
        require(digest(path.parent/'counts.npz')==rec['counts'],'Changed model artifact')
        if fold==-1:
            prior = development.classifier.load('center',device='cpu')
            source = rec['provenance']['source']
            label = '0'
        else:
            train,hold = x.outer.split(data,folds,fold)
            require(np.array_equal(rec['train'],train) and np.array_equal(rec['hold'],hold),'Wrong fold split')
            prior = split.fitted.load('center',fold,train,hold,device='cpu')
            source = rec['source']
            label = 'only_prior0'
        require(source==model.signature['checkpoint'],'Mismatched weights')
        head,evidence = x.v.restore(rec['training'][label]['config'],'cpu')
        cases[fold] = prior,head,evidence
    return data,folds,cases


def classify(prob,head=None):
    """Reproduce a cold readout: occupancy and semantic biases may differ.

    Poses and routes cannot change the current location on this single-frame
    branch. Keep soft probabilities for matching, even at missed sites.
    """
    if head is None:
        weights = prob
        hard = weights.argmax(-1)
    else:
        weights = prob*head.occupancy.bias.exp()
        hard = (prob[...,:17]*head.bias[:17].exp()).argmax(-1)
        hard.masked_fill_(weights.argmax(-1)==17,17)
        weights = weights/weights.sum(-1,keepdim=True).clamp_min(1.e-12)
    body = weights[...,MOBILE]
    return hard.byte(),body.amax(2).half(),body.sum(3).half()


def summaries(logits,trace,shifted,head,evidence,image):
    require(evidence.mode=='only_prior' and head.mode=='flux','Unexpected prediction mode')
    initial = logits.softmax(-1).half().float()
    values = [classify(initial),classify(initial,head)]
    for obs in (trace,shifted):
        p = evidence.volume(logits,obs,2).float()
        values.append(classify(p,head))
    labels,peak,height = (torch.stack(group) for group in zip(*values))
    ctx = torch.nn.functional.avg_pool2d(image,2,2)[0].permute(2,1,0).half()
    hint = torch.stack([u[:,:17].float().square().view(100,100,8,17).sum(2).half() for u in (trace,shifted)])
    return {k:v.contiguous().numpy() for k,v in
            [('labels',labels),('peak',peak),('height',height),('rgb',ctx),('prior',hint)]}


@torch.inference_mode()
def collect(model,camera,prior,head,mod):
    image,k,e = camera
    base,tapped = control.prev.separate(image)
    def pred(_,xyz):
        return prior(tapped,xyz)
    mat = control.visual.lift.obtain(model,pred,base,k,e)
    bev = control.visual.distribute(mat,'blind')
    raw = model.spatial(bev)[0]
    def wrong(z):
        return z.reshape(6,16,44,-1).roll(22,2).reshape_as(z)
    displaced = x.tr.reduce(x.o.flatten(mat.p),mat.valid,mat.loc,wrong(mat.z),wrong(mat.a),'paired',2).half()
    return summaries(raw,mat.field,displaced,head,mod,bev)


def main(args):
    torch.set_num_threads(args.threads)
    dest = args.work/args.name
    result = args.out/(args.name+'.json')
    require(not dest.exists() and not result.exists(),'New export only')
    model = t.cache.ref.Reference(args.source)
    data,folds,cases = setup(args.name,model)
    dest.mkdir(parents=True)
    lines = []
    start = time.monotonic()
    for j in range(len(folds)):
        fold = int(folds[j])
        if args.name=='train':
            require(j in json.loads(artifact(fold).read_text())['hold'],'Training overlap')
        packet = collect(model,x.c.frame(data,j,'cpu'),*cases[fold])
        require(all(np.isfinite(v).all() for v in packet.values()),'Nonfinite feature')
        path = dest/f'{j}.npz'
        np.savez(path,**packet)
        lines.append(dict(token=str(data.geometry['tokens'][j]),scene=str(data.geometry['scenes'][j]),
                          held_out=fold,sha=digest(path)))
        if j%25==0:
            print(j,round(time.monotonic()-start,1),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    rec = dict(files=files(args.name),source=model.signature['checkpoint'],arms=CUES,frames=lines,seed=0,
               mobile=MOBILE,threads=args.threads,seconds=time.monotonic()-start)
    result.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--name',choices=('train','test'),default='train')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
