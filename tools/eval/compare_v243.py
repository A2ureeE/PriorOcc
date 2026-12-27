"""Evaluate alternative class decisions on identical predicted occupied sites."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v240 as student, roles_v243 as r, audit_v211 as audit
from tools.eval import compare_v242 as mix, mass_v229 as geom

c,t = student.c,student.t
require,digest = c.require,c.digest
ORIGINS = {'full':'v240/full_agree_0','prior':'v236/inverse8','geometry':'v229/all_restore',
           'pixel':'v242/pixel','paired':'v242/control','ground':'v223/other'}


def build(model,name):
    if name=='full':
        return student.Front(model,'full_agree_0')
    if name=='geometry':
        return geom.Front(model,'all_restore',None)
    if name=='ground':
        return c.Spatial(model,'other',c.train_weight().cuda())
    prior = student.f.load(0).cuda().eval().requires_grad_(False)
    if name=='prior':
        return student.base.Front(model,prior,'inverse8')
    if name not in ('paired','pixel'):
        raise ValueError('Unknown front')
    meta = json.loads(Path('experiment_reports/v242/schedule.json').read_text())
    require(meta['anchors']==206,'Partial data')
    return mix.Front(model,prior,'control' if name=='paired' else name,torch.tensor(meta['mean'],device='cuda'))


def frozen(model,folder,dev):
    baseline,idx,rec = audit.load(folder)
    require(rec['provenance']['source']==model.signature['checkpoint'] and
            rec['camera']==digest(t.cache.REPORT),'Wrong encoder or feature archive')
    for k,a in [('indices',dev.ids),('scenes',dev.scenes),('tokens',dev.geometry['tokens'])]:
        np.testing.assert_array_equal(idx[k],a)
    return baseline,{s:t.fp.PathHead.restore('fixed_flux',rec['training'][str(s)]['config']).cuda().eval()
                     for s in t.SEEDS}


def select(pair,table,k,first,ids,head):
    obs = t.fp.query(pair,table,ids)
    if first:
        obs[:,1::2] = 0.
        obs[:,4] = 0.
    sem = head(obs,k)[:,:17]
    occ = head.occupancy(obs,k)[:,:17]
    return r.labels(sem,head.bias[:17],occ)


def summarize(out,tally,dev,order,modes,extra):
    out.mkdir(parents=True)
    metrics = c.summarize(out,tally,dev,order,modes)
    extra.update(metrics=metrics,counts=digest(out/'counts.npz'),program=digest(Path(__file__)))
    (out/'results.json').write_text(json.dumps(extra,indent=2,allow_nan=False)+'\n')
    for name in dict.fromkeys(m[:-1] for m in modes):
        print(out.name,name,*[round(np.mean([metrics[name+str(s)][k] for s in t.SEEDS]),4)
                              for k in ('now','future_mean','two_seconds')],flush=True)


def observe(front,dev,order):
    prev = None
    for j in order:
        cold = not bool(dev.geometry['gaps'][j,1])
        require(cold==(j==0 or dev.scenes[j]!=dev.scenes[j-1]),'Wrong reset')
        raw = front(*c.frame(dev,j))
        now = raw.softmax(-1).half().contiguous()
        yield j,cold,(now if cold else prev,now),t.get_pose(dev.geometry,j)
        prev = now


@torch.inference_mode()
def evaluate(model,name,dev,gt,out,smoke):
    start = time.monotonic()
    folder = Path('experiment_reports')/ORIGINS[name]
    baseline,heads = frozen(model,folder,dev)
    front = build(model,name)
    configs = {s:t.kernel.prepare(h) for s,h in heads.items()}
    order = list(range(4 if smoke else len(dev.ids)))
    modes = [key+str(s) for s in heads for key in r.MODES]
    tally = torch.zeros(len(modes),len(order),5,18,18,device='cuda',dtype=torch.int32)
    same,total = torch.zeros(2,device='cuda',dtype=torch.int64).unbind()
    for j,cold,pair,pose in observe(front,dev,order):
        native = {s:t.kernel.predict(pair,pose,cfg,first=cold) for s,cfg in configs.items()}
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            table = t.fp.indices(pose,k,200,200,'cuda')
            i = dev.ids[j+k]
            for s,h in heads.items():
                ref = native[s][k].flatten()
                ids = torch.where(ref!=17)[0]
                pred = select(pair,table,k,cold,ids,h)
                same.add_((pred[0]==ref[ids]).sum())
                total.add_(ids.numel())
                start_idx = s*len(r.MODES)
                tally[start_idx:start_idx+len(r.MODES),j,k] = r.histogram(pred,ids,gt[0][i].cuda(),gt[1][i].cuda())
    error = 1.-same.item()/total.item()
    require(error<1.e-4,'MAP replay mismatch')
    values = tally.cpu().numpy()
    replay = {}
    for s in heads:
        original = baseline['fitted'+str(s)][order]
        predicted = values[modes.index('fitted'+str(s))]
        np.testing.assert_array_equal(predicted.sum(-1),original.sum(-1))
        replay[s] = float(np.abs(predicted-original).sum()/2/original.sum())
        require(replay[s]<1.e-4,'Changed comparison')
    extra = dict(arm=name,origin=str(folder),source=digest(folder/'results.json'),classifier=digest(Path(r.__file__)),
                 smoke=smoke,replay=replay,argmax_error=error,seconds=time.monotonic()-start)
    summarize(out/name,values,dev,order,modes,extra)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--modes',nargs='+',default=['full','prior','geometry'],choices=list(ORIGINS))
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Fresh experiment required')
    model,_ = c.models(args.source)
    data,gt = c.observations()
    for name in args.modes:
        evaluate(model,name,data['test'],gt['test'],args.out,args.smoke)
