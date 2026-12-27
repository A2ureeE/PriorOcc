"""Check a one-pass descriptor on first and last anchors of every outer scene."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cache_v174 as cache
from tools.eval import full_v174 as full
from tools.eval import shape_v174 as shape
from tools.eval import summarize_v169 as stats


@contextmanager
def capture(model):
    values = []
    def observe(module,args,y):
        values.append((args[0],y))
    hook = model.lifter.s_vis.register_forward_hook(observe)
    try:
        yield values
    finally:
        hook.remove()


def camera_vectors(xy,ctx,logits,s2e,intrinsics):
    coords = (xy.numpy().astype(float)+.5)*.4-40.
    points = np.column_stack((coords,np.ones(len(xy))))
    sites,rays,_ = full.m.probe.cdf.project(points,s2e,intrinsics)
    q = logits.softmax(1)[:,[4,7]]
    img = F.normalize(ctx-ctx.mean((0,2,3),keepdim=True),dim=1)
    x = torch.cat([q,img],1).permute(0,2,3,1).reshape(-1,2+ctx.shape[1])
    code = x.new_zeros(len(xy),x.shape[1])
    i = torch.as_tensor(sites)
    code.index_add_(0,i,x[rays])
    code /= torch.bincount(i,minlength=len(xy))[:,None].clamp_min(1)
    code[:,:2] = code[:,:2].clamp_min(0.).sqrt()
    return code.half()


def selected(now):
    # A winning class has at least the average posterior. Use a strict
    # conservative bound to keep ties and possible rounding at p=1/18.
    peak = now[...,4].amax(2)
    q = (peak>=1./19).nonzero()
    values = now[q[:,0],q[:,1]]
    hard = values.argmax(-1)
    keep = (hard==4).any(1)
    xy = q[keep]
    return peak.half().numpy(),xy,hard[keep],values[keep][:,:,[4,7]].half()


def prepare(now,ctx,logits,s2e,intrinsics):
    peak,xy,label,scores = selected(now)
    camera = camera_vectors(xy,ctx,logits,s2e,intrinsics)
    part = shape.components(dict(xy=xy.numpy(),label=label.numpy(),
                                 scores=scores.numpy(),camera=camera.numpy()),4)
    return part,peak,xy


def compare(a,b):
    aa,pa,xa = a
    bb,pb,xb = b
    if not torch.equal(xa,xb) or not np.array_equal(pa,pb):
        raise ValueError('Changed candidate or peak map')
    for name in ('index','group','xy','weight','size','image'):
        if not np.array_equal(getattr(aa,name),getattr(bb,name)):
            raise ValueError('Changed component '+name)


@torch.no_grad()
def probe(out):
    if out.exists():
        raise FileExistsError(out)
    d = full.m.load_data()
    samples = []
    inputs = {str(p):stats.digest(p) for p in map(Path,(__file__,full.__file__,shape.__file__))}
    for seed in (0,1):
        for fold,scenes in full.m.FOLDS.items():
            folder = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
            model,_,_ = cache.restore(d.pack,folder,fold,seed)
            inputs[str(folder/'student.pth')] = stats.digest(folder/'student.pth')
            for scene in scenes:
                ids = [d.ids[j] for j in sorted(d.anchors) if d.pack['scenes'][d.ids[j]]==scene]
                for i in (ids[0],ids[-1]):
                    feat = d.pack['feats'][i].float()
                    s2e,intr = d.pack['s2e'][i],d.pack['K'][i]
                    pts = full.m.bench.make_frustum_ego(s2e,intr,'cpu')
                    with capture(model) as evidence:
                        raw = model.forward_frame(feat,None,pts)[0][0].softmax(-1).half().contiguous()
                    if len(evidence)!=1:
                        raise ValueError('Expected one invocation of the prior head')
                    now = full.m.tp.normalized(raw)
                    obs = SimpleNamespace(i=i,feat=feat,raw=raw)
                    durations = []
                    for j in range(4):
                        elapsed = {}
                        for mode in (('sparse','reference') if j%2==0 else ('reference','sparse')):
                            start = monotonic()
                            if mode=='sparse':
                                candidate = prepare(now,*evidence[0],s2e,intr)
                            else:
                                original = full.prepare(obs,model,d.pack,now)[:3]
                            elapsed[mode] = (monotonic()-start)*1000
                        compare(candidate,original)
                        if j:
                            durations.append([elapsed['sparse'],elapsed['reference']])
                    samples.append([seed,scene,i,len(candidate[2]),candidate[0].count,
                                    *np.median(durations,axis=0)])
    out.mkdir(parents=True)
    path = out/'timing.csv'
    stats.write(path,('seed','scene','anchor','pillars','footprints','sparse_ms','reference_ms'),samples)
    values = np.asarray([r[-2:] for r in samples])
    result = dict(inputs=inputs,frames=len(samples),output=stats.digest(path),
                  median_ms=np.median(values,axis=0).tolist(),
                  mean_ms=values.mean(0).tolist(),order=['sparse','reference'],
                  pillars=sum(r[3] for r in samples),threads=torch.get_num_threads())
    print(result['frames'],result['pillars'],result['median_ms'],result['mean_ms'])
    (out/'checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v174/sparse'))
    full.m.initialize(0)
    torch.set_num_interop_threads(1)
    probe(cli.parse_args().out)
