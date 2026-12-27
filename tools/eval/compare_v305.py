"""Re-estimate motion and classification together for every visual experiment."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import json
import sys
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v299 as visual, compare_v300 as temporal, halo_v305 as halo

engine,digest,require = temporal.engine,temporal.digest,temporal.require
x,t,old,fit = temporal.x,temporal.t,temporal.old,temporal.fit
ARMS = ('base','latest','height','height_latest','constant','constant_latest',
        'joint_latest','mean_latest','wrong_latest')


def files(name):
    paths = [Path(__file__),Path(halo.__file__),halo.SOURCE,Path(visual.__file__),Path(temporal.__file__)]
    paths.extend(Path('experiment_reports')/k/name/'record.json' for k in ('v299/mixboth','v300'))
    return {**visual.files(name,visual.train.ROOT),**temporal.files(name,fit.ROOT),
            **{str(p):digest(p) for p in paths}}


def weights(net,data,folds,name):
    code = fit.files()
    result = {}
    for i in set(folds):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else fit.fit.fits.split(data,folds,k)
        result[i] = fit.read('motion',k,a,b,net.signature['checkpoint'],code,fit.ROOT)
    return result


class Memory:
    def __init__(self):
        self.history = engine.fast.History()
        self.previous = None

    def observe(self,raw,data,step,weights,verify):
        j = step.index
        now = engine.reference.columns.compact(raw.float().softmax(-1).half().contiguous()).cpu().numpy()
        gap = data.geometry['gaps'][j]
        links = self.history.step(now,data.geometry['prev2cur'][j],gap)
        require((links is None)==(gap[0]<=0.),'Unexpected history length')
        before,self.previous = self.previous,now
        if links is None:
            return [None,None,None]
        past = halo.expand(links[1],before,verify)
        latest = []
        for w in weights:
            new = halo.continuation(links[0],float(gap[1]),w)
            if verify:
                # Recreate the original motion features without feeding the
                # current query any information from the scoring process.
                current = (now[:,:,1:9].astype(float),)
                prev = (before[:,:,1:9].astype(float),)
                full = fit.descriptors(links,current,prev,data.geometry,j)[0]
                np.testing.assert_array_equal(full[:,:4],halo.features(links[0],float(gap[1])))
                expected = temporal.shared.resolve(links[0],full,w,'motion')
                np.testing.assert_allclose(expected.weight,new.weight,rtol=1.e-12,atol=1.e-12)
            latest.append((halo.expand(new,now,verify),past))
        return [links,*latest]


def predict(a,b,maps,step,cfg,link):
    if link is None:
        return t.kernel.predict((b,a),step.pose,cfg,first=step.cold)
    left = engine.sparse.transfer(a,link[0])
    right = engine.sparse.transfer(b,link[1],True)
    return old.route.predict(b,a,maps,cfg,left,right)


def compare(cm,arms,name,checks):
    for here,folder,there in checks:
        source = Path('experiment_reports')/folder/name
        require(digest(source/'counts.npz')==json.loads((source/'record.json').read_text())['outputs']['counts'],
                'Reference archive mismatch')
        with np.load(source/'counts.npz',allow_pickle=False) as f:
            other = f['cm'][list(f['arms']).index(there)][:,:cm.shape[2]]
            diff = int(np.abs(cm[arms.index(here)].astype('i8')-other).sum()//2)
            print(name,here,'vs',folder,there,diff,flush=True)
            require(diff/other.sum()<1.e-5,'Lost previous model')


def observe(net,frame,view,models,verify):
    students,heads,channel = models
    old_raw,old_hint = view[0](*frame)
    yield 'legacy',old_raw,old_hint,view[1]
    layer = visual.layer
    bundle = layer.prepare(net,frame,students,verify)
    raw = net.spatial(bundle.grid)[0]
    if verify:
        require((raw-old_raw).norm()/(raw.norm()+1.e-10)<.0001,'Changed height backbone')
    yield 'height',raw,bundle.cue,heads
    for key in ('constant','joint','mean','wrong'):
        yield key,net.spatial(layer.write(bundle,key,channel[key]))[0],bundle.cue,heads


@torch.inference_mode()
def run(net,name,args):
    start = monotonic()
    root = args.out/name
    require(not root.exists(),'New experiment only')
    source = files(name)
    data,images,gt,folds,baseline = temporal.ref.dataset(name,net)
    study = visual.models(net,data,folds,name,visual.train.ROOT)
    motion = weights(net,data,folds,name)
    plan = old.bank.prepare_eval(data,gt,list(range(len(folds))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((len(ARMS),2,n,2,2),'f8')
    scenes = sorted(set(data.scenes))
    events = np.zeros((len(ARMS),2,len(scenes),4,18,18,18),'i8')
    links = {}
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        key = folds[j]
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda')) if data.geometry['gaps'][j,0]>0. else None
        preds = [[] for _ in ARMS]
        frame = x.c.frame(images,j)
        for arm,raw,cue,heads in observe(net,frame,baseline[key],study[key],step.cold):
            if arm not in links:
                links[arm] = Memory()
            paths = links[arm].observe(raw,data,step,motion[key],True)
            names = ['base','latest'] if arm=='legacy' else [arm,arm+'_latest']
            for s,(cfg,mod) in enumerate(heads):
                a = mod.volume(raw,cue,2)
                b = a if step.cold else states[arm,s]
                for model,mv in zip(names,(paths[0],paths[s+1])):
                    if model not in ARMS:
                        continue
                    k = ARMS.index(model)
                    preds[k].append(predict(a,b,maps,step,cfg,mv))
                    if mv is not None:
                        stats[k,s,j] = [[len(p.site),p.weight.sum()] for p in mv]
                states[arm,s] = a
        cm[:,:,j],changes = temporal.score(preds,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in preds for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),flush=True)
        del preds
    compare(cm,ARMS,name,[('latest','v300','latest'),('height','v299/mixboth','height'),
                          ('constant','v299/mixboth','constant')])
    require(source==files(name),'Source changed')
    temporal.finish(root,data,folds,name,ARMS,cm,events,stats,args.smoke,source,start)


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
