"""Test semantic placement using the same visual features and raw M1 decoder."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import sys
import json
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import lift_v294 as layer, compare_v292 as prior

trained,field,x,t = layer.fit,layer.field,layer.x,layer.t
ref,digest,require,count = prior.ref,prior.digest,prior.require,prior.count
CASES = {'base':('full','flat'),**layer.MODES}


def files(name,fit):
    paths = [Path(__file__),Path(layer.__file__),Path(layer.visual.__file__),Path(prior.__file__),
             Path(ref.__file__),Path(ref.dev.features.__file__),ref.dev.features.OUT,
             Path('experiment_reports/v290')/name/'record.json']
    for k in (range(4) if name=='train' else [-1]):
        paths.extend(fit/arm/str(k)/'record.json' for arm in layer.m.MODES)
    return {**trained.files(),**{str(p):digest(p) for p in paths}}


def models(net,name,data,groups,fit):
    bundles = {}
    require(net.signature['checkpoint']==json.loads(trained.occupancy.OUT.read_text())['source'],
            'Changed camera backbone')
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k==-1 else trained.split(data,groups,k)
        bundles[i] = {tag:trained.open_model(tag,k,a,b,fit) for tag in layer.m.MODES}
    return bundles


def predict(net,frame,students,check=False):
    packet = layer.prepare(net,*frame)
    base = layer.project(packet)
    pred,energy,mass = [],[],[]
    indices = None
    for key,(tag,mode) in CASES.items():
        new,(i,b,value) = layer.reassign(packet,students[tag],mode,check)
        if key=='base':
            grid = base
            indices = i,b
            if check:
                zero = layer.project(packet,new)
                require((grid-zero).norm()<grid.norm()*.0001,'Location control does not recover visual baseline')
        else:
            grid = layer.project(packet,new)
            if check:
                require(torch.equal(i,indices[0]) and torch.equal(b,indices[1]),'Different image support')
        raw = net.spatial(grid)[0]
        pred.append(raw.argmax(-1).byte())
        energy.append((grid-base).square().sum())
        mass.append((new,value))
    camera = packet.camera
    valid = packet.support.valid
    lost = camera.valid&~valid
    sizes = torch.stack([base.square().sum(),camera.valid.sum(),lost.sum(),
                         (camera.p*lost).sum(),(camera.p*camera.valid).sum(),*energy])
    return torch.stack(pred),sizes,(camera.p,indices,valid,mass)


def diagnostics(details,labels):
    p,(i,b),valid,all_mass = details
    return torch.stack([layer.distance_summary(p,new,valid,labels,(i,b,value))
                        for new,value in all_mass]).cpu().numpy()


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
    if name=='train':
        y = trained.targets(data,trained.f.labels.load(data)[0][1])
    diag = []
    start = monotonic()
    for j in range(n):
        pred,scale,details = predict(net,x.c.frame(images,j),subjects[groups[j]],check=(j%40==0))
        i = data.ids[j]
        cm[:,j] = count(truth[i],masks[i],pred)
        energy[j] = scale.cpu().numpy()
        if name=='train':
            diag.append(diagnostics(details,y[j].cuda()))
        del details
        if j%40==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    require(sources==files(name,args.fit) and np.isfinite(energy).all(),'Changed inputs')
    path = root/'counts.npz'
    root.mkdir(parents=True)
    np.savez_compressed(path,cm=cm,arms=list(CASES),energy=energy,ray=np.array(diag),tokens=data.geometry['tokens'][:n],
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
