"""Refit the same two temporal heads for each candidate front end.

A front end can read calibrated cameras and its own frozen weights, never a
label, scene id or future observation. Targets are passed only to the sampler
and scorer. All four evaluation scenes have been used for development.
"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import temporal_v211 as t, quick_v217 as quick, study_v213 as ablate

require,digest = t.require,t.cache.digest
BASE = Path('experiment_reports/v211_temporal')
VARIANTS = ('native','drop','floor','top2','other','trim_ground','trim_other','other2')
RETAIN = ('native','drop','floor','top2','other','trim_ground')


def models(source):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model = t.cache.ref.Reference(source).cuda().eval().requires_grad_(False)
    heads,rec = ablate.heads()
    require(rec['source']==model.signature['checkpoint'],'Mismatched camera weights')
    return model,heads


def observations():
    p = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    p = {k:p[k] for k in ('scenes','gt_paths','has_prev')}
    data = {k:t.split_data(k,p) for k in ('train','test')}
    require(not set(data['train'].scenes).intersection(data['test'].scenes),'Split overlap')
    gt = {k:t.train.score_targets(p,v.ids) for k,v in data.items()}
    return data,gt


def train_weight():
    folder = quick.prior.OUTPUT
    report = json.loads((folder/'summary.json').read_text())
    rec = report['identity']
    require(rec['archive']==digest(t.cache.REPORT) and len(rec['fold'])==6,'Bad training folds')
    weights,_ = quick.prior.read(rec)
    require(weights.shape==(4,257),'Need four training-only fits')
    # Frozen average, no scene-dependent choice at either train or development.
    return weights.mean(0)


def frame(split,j,device='cuda'):
    x = split.features[j].to(device)
    k,p = (torch.as_tensor(split.geometry[key][j:j+1],device=device) for key in ('K','lidar'))
    return x,k,p


class Spatial:
    def __init__(self,model,name,weight):
        require(name in VARIANTS,'Unknown geometry control')
        self.model,self.name,self.weight = model,name,weight

    def __call__(self,x,k,pose):
        if self.name=='floor':
            bev = t.space.lift(self.model,x,k,pose,floor_xy=True,floor_z=True)
        else:
            bev = quick.lift(self.model,x,k,pose,self.name,self.weight)
        return self.model.spatial(bev)[0]


@torch.no_grad()
def collect(front,train,gt,smoke):
    require(train.name=='train','Temporal calibration is training only')
    labels,masks = gt
    bank = {s:[] for s in t.SEEDS}
    for j,i in enumerate(train.ids):
        now = front(*frame(train,j))
        if j in train.anchors:
            t.mini_scores.validate_step(train.ids,train.scenes,j,4,train.anchors)
            require(j>=2 and train.geometry['gaps'][j].min()>0,'Incomplete history')
            pose = t.get_pose(train.geometry,j)
            maps = torch.stack([t.fp.indices(pose,k,200,200,'cuda').T for k in range(5)]).long()[None]
            for s in t.SEEDS:
                ids,target = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,s)
                votes = t.w.selected_votes(now[None],prev[None],maps,ids.cuda()[None])
                bank[s].append((votes.half().cpu(),target))
            if smoke and len(bank[0])==4:
                break
        prev = now
    return bank


def fit(front,train,gt,smoke):
    bank = collect(front,train,gt,smoke)
    heads,training = {},{}
    for s in t.SEEDS:
        heads[s],training[s] = t.fitted(bank.pop(s),s,smoke)
    return heads,training


def summarize(out,tally,dev,order,modes):
    rows = {i:{'token':str(tok)} for i,tok in zip(dev.ids,dev.geometry['tokens'])}
    z = SimpleNamespace(ids=dev.ids,anchors=dev.anchors,scenes=dev.scenes,rows=rows)
    rec = t.score.summarize(out,tally,z,order,modes)
    return {name:{k.removeprefix('static_'):v for k,v in row.items()} for name,row in rec.items()}


def reference_support(out,modes,repeat=False):
    with np.load(out/'counts.npz',allow_pickle=False) as results, np.load(BASE/'counts.npz',allow_pickle=False) as base:
        idx = results['positions']
        for k in ('indices','tokens','scenes','anchor'):
            np.testing.assert_array_equal(base[k][idx],results[k])
        np.testing.assert_array_equal(results['cm'][0].sum(-1),base['cm'][0,idx].sum(-1))
        pairs = dict(static='static',frozen0='fitted0',frozen1='fitted1')
        checks = {}
        if repeat:
            for n,m in pairs.items():
                x = results['cm'][list(modes).index(n)].astype(np.int64)
                y = base['cm'][list(base['modes']).index(m),idx]
                checks[n] = float(np.abs(x-y).sum()/2/x.sum())
            require(max(checks.values())<1.e-4,'Original paths do not match')
    return checks


@torch.inference_mode()
def evaluate(out,front,dev,gt,heads,frozen,smoke,repeat=False):
    require(dev.name=='test','Must score on exact development frames')
    order = list(range(3 if smoke else len(dev.ids)))
    labels,masks = gt
    modes = ['static']+[name+str(s) for s in t.SEEDS for name in ('frozen','fitted','no_image_history')]
    tally = np.zeros((len(modes),len(order),5,18,18),dtype=np.int32)
    old = {s:t.kernel.prepare(h) for s,h in frozen.items()}
    new = {s:t.kernel.prepare(h) for s,h in heads.items()}
    previous = None
    for j in order:
        cold = not bool(dev.geometry['gaps'][j,1])
        require(cold==(j==0 or dev.scenes[j]!=dev.scenes[j-1]),'Wrong scene reset')
        raw = front(*frame(dev,j))
        now = raw.softmax(-1).half().contiguous()
        pose = t.get_pose(dev.geometry,j)
        pair = (now if cold else previous,now)
        pred = [t.static_labels(raw,pose)]
        for s in t.SEEDS:
            pred.extend([t.kernel.predict(pair,pose,old[s],first=cold).cpu().numpy(),
                         t.kernel.predict(pair,pose,new[s],first=cold).cpu().numpy(),
                         t.kernel.predict((now,now),pose,new[s],first=True).cpu().numpy()])
        previous = now
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            i = dev.ids[j+k]
            gt_now,mask = labels[i].numpy(),masks[i].numpy()
            for n,arr in enumerate(pred):
                tally[n,j,k] = t.mini_scores.confusion(gt_now,mask,arr[k])
    out.mkdir(parents=True)
    metrics = summarize(out,tally,dev,order,modes)
    return metrics,reference_support(out,modes,repeat)


def run(out,front,data,gt,frozen,smoke,provenance,repeat=False):
    require(not out.exists(),'Refuse to overwrite a comparison')
    start = time.monotonic()
    heads,training = fit(front,data['train'],gt['train'],smoke)
    fit_seconds = time.monotonic()-start
    metrics,checks = evaluate(out,front,data['test'],gt['test'],heads,frozen,smoke,repeat)
    res = dict(provenance=provenance,camera=digest(t.cache.REPORT),checkpoint=digest(BASE/'results.json'),
               training=training,smoke=smoke,checks=checks,counts=digest(out/'counts.npz'),
               metrics=metrics,program=digest(Path(__file__)),fit_seconds=fit_seconds,
               seconds=time.monotonic()-start)
    (out/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(out.name,round(res['seconds'],1),*[[round(np.mean([metrics[m+str(s)][k] for s in t.SEEDS]),5)
          for k in ('now','future_mean','two_seconds')] for m in ('frozen','fitted','no_image_history')],flush=True)
    return heads,metrics


def main(args):
    require(len(args.modes)==len(set(args.modes)) and not args.out.exists(),'Expected fresh comparison')
    model,frozen = models(args.source)
    data,gt = observations()
    w = train_weight().cuda()
    for name in args.modes:
        source = dict(mode=name,source=model.signature['checkpoint'],geometry='lidar',
                      low=digest(Path(quick.__file__)),ground=digest(quick.prior.OUTPUT/'summary.json'),
                      ground_fold_average=w.tolist() if name in ('trim_ground','trim_other','other','other2') else None)
        run(args.out/name,Spatial(model,name,w),data,gt,frozen,args.smoke,source,repeat=name=='native')
        gc.collect()


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--modes',choices=VARIANTS,nargs='+',default=RETAIN)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
