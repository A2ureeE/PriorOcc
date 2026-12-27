"""Evaluate semantic writing at full resolution, before any time correction."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import json
import sys
import gc
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v292 as trained, compare_v285 as ref

layer,field,x,t = trained.layer,trained.field,trained.x,trained.t
digest,require = ref.digest,ref.require
CASES = {'base':None,
         'signed':('signed','signed'),'signed_wrong':('signed_wrong','signed_wrong'),
         'joint':('joint','joint'),'mean':('mean','mean'),'joint_wrong':('joint_wrong','joint_wrong'),
         'signed_negative':('signed','minus'),'signed_shift':('signed','shift_signed'),
         'joint_mean':('joint','mean'),'joint_reverse':('joint','reverse'),
         'joint_shift':('joint','shift_joint'),'signed_reverse':('signed','reverse_signed')}


def files(name,fit):
    paths = [Path(__file__),Path(ref.__file__),Path(ref.dev.features.__file__),ref.dev.features.OUT,
             Path('experiment_reports/v290')/name/'record.json']
    for k in (range(4) if name=='train' else [-1]):
        paths.extend(fit/arm/str(k)/'record.json' for arm in layer.ARMS)
    return {**trained.sources(),**{str(p):digest(p) for p in paths}}


def models(net,name,data,groups,fit):
    all_models = {}
    inputs = trained.sources()
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k==-1 else trained.student.split(data,groups,k)
        students = {tag:field.load(tag,k,a,b) for tag in layer.STUDENTS}
        weights = {arm:trained.load(arm,k,a,b,net.signature['checkpoint'],inputs,fit) for arm in layer.ARMS}
        all_models[i] = students,weights
    return all_models


def build(chart,students,check):
    aligned = layer.maps(students['height'],chart,['joint','mean','signed','reverse','minus'],check)
    displaced = layer.maps(students['displaced'],chart,['joint','signed'],check)
    wrong = layer.maps(students['height'],chart,['joint','signed'],check,wrong=True)
    values = {**aligned,**{k+'_wrong':v for k,v in displaced.items()},
              **{'shift_'+k:v for k,v in wrong.items()},
              'reverse_signed':aligned['reverse']-aligned['mean']}
    if check:
        torch.testing.assert_close(values['signed'],values['joint']-values['mean'],rtol=1.e-5,atol=1.e-5)
        torch.testing.assert_close(values['reverse'].sum(0),values['joint'].sum(0),rtol=5.e-5,atol=.001)
    return values


def predict(net,frame,students,weights,check=False):
    chart = layer.prepare(net,*frame)
    designs = build(chart,students,check)
    predictions,energy = [],[]
    for choice in CASES.values():
        grid = chart.grid
        if choice:
            key,kind = choice
            grid = layer.write(grid,designs[kind][None],weights[key])
        raw = net.spatial(grid)[0]
        predictions.append(raw.argmax(-1).byte())
        energy.append((grid-chart.grid).square().sum())
    lost = chart.camera.valid&~chart.support.valid
    sizes = torch.stack([chart.grid.square().sum(),chart.camera.valid.sum(),lost.sum(),
                         (chart.camera.p*lost).sum(),(chart.camera.p*chart.camera.valid).sum(),*energy])
    return torch.stack(predictions),sizes


def count(labels,mask,predictions):
    ids = torch.where((mask&(labels<18)).flatten())[0]
    truth = labels.flatten()[ids].numpy().astype('i4')
    values = predictions.flatten(1).index_select(1,ids.to(predictions.device)).cpu().numpy()
    require(values.max()<18 and len(ids)>0,'Invalid labels')
    return np.stack([np.bincount(v+18*truth,minlength=324).reshape(18,18) for v in values])


@torch.inference_mode()
def run(net,name,args):
    root = args.out/name
    require(not root.exists(),'Fresh scores only')
    sources = files(name,args.fit)
    if name=='train':
        data,pack = x.f.labels.open_train()
        groups = x.outer.grouping(data)
    else:
        pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
        data = t.split_data(name,pack)
        groups = np.zeros(len(data.ids),int)
    subjects = models(net,name,data,groups,args.fit)
    images = ref.dev.features.attach(data)
    truth,masks = t.train.score_targets(pack,data.ids)
    n = 3 if args.smoke else len(data.ids)
    cm = np.zeros((len(CASES),n,18,18),'i4')
    energy = np.empty((n,5+len(CASES)),dtype='f8')
    start = monotonic()
    for j in range(n):
        pred,scale = predict(net,x.c.frame(images,j),*subjects[groups[j]],check=(j%40==0))
        i = data.ids[j]
        cm[:,j] = count(truth[i],masks[i],pred)
        energy[j] = scale.cpu().numpy()
        if j%40==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(sources==files(name,args.fit) and np.isfinite(energy).all(),'Changed inputs')
    path = root/'counts.npz'
    root.mkdir(parents=True)
    np.savez_compressed(path,cm=cm,arms=list(CASES),energy=energy,tokens=data.geometry['tokens'][:n],
                        scenes=np.asarray(data.scenes)[:n],folds=groups[:n],positions=np.arange(n))
    rec = dict(inputs=sources,name=name,smoke=args.smoke,frames=n,source=net.signature['checkpoint'],
               arms=list(CASES),columns=['input','valid','removed','removed_mass','valid_mass',*CASES],
               seconds=monotonic()-start,hash=digest(path))
    (root/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fit',type=Path,default=trained.ROOT)
    parser.add_argument('--names',choices=['train','test'],nargs='+',default=['train','test'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    model = x.backbone(args.source)
    for sample in args.names:
        run(model,sample,args)
        gc.collect()
        torch.cuda.empty_cache()
