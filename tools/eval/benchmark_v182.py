"""Compare dense and sparse CPU transfer from existing FP16 camera posterior.

First and last valid anchors of each of the six held-out scenes per seed.
No ground truth, scoring masks or future inputs are loaded by the replay.
Times cover the postprocessor, not the camera model or trajectory scoring.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v182 as ev
from tools.eval import compact_v182 as small

fit,prop,sparse,m,stats = ev.fit,ev.prop,ev.fit.sparse,ev.m,ev.stats
TIMES = ('select_ms','match_gate_ms','transfer_05_ms','transfer_10_ms','total_ms')


def vision(pack,i,model):
    s2e,K = pack['s2e'][i],pack['K'][i]
    pts = m.bench.make_frustum_ego(s2e,K,'cpu')
    with sparse.capture(model) as evidence:
        out = model.forward_frame(pack['feats'][i].float(),None,pts)[0][0]
        raw = out.softmax(-1).half().contiguous()
    if len(evidence)!=1:
        raise ValueError('Unexpected sharing')
    return raw,*evidence[0],s2e,K


def propose(inputs,prior,pose,dt,mode,models,compact):
    tic = monotonic()
    if compact:
        now = small.prepare(*inputs)
        part,peak,xy = now.shape,now.peak,now.xy
    else:
        now = m.tp.normalized(inputs[0])
        part,peak,xy = sparse.prepare(now,*inputs[1:])
    data = monotonic()
    p = prop.propose((part,peak),prior,pose,dt)
    gate = prop.acceptance(p,mode,models.get(mode))
    setup = monotonic()
    patches,times = [],[]
    for k in (1,2):
        if compact:
            patch = small.forward(now,p,gate[:,k-1],k)
        else:
            packet = ev.transfer.plan(now,p,k)
            patch = ev.transfer.patch(now,packet,gate[:,k-1],'forward')
            del packet
        times.append(monotonic())
        patches.append(patch)
    metrics = np.diff([tic,data,setup,*times])*1000
    return ((part,peak,xy),p,gate,patches),np.r_[metrics,(times[-1]-tic)*1000]


def verify(reference,candidate):
    a,p,x,baseline = reference
    b,q,y,patches = candidate
    sparse.compare(a,b)
    if any(not np.array_equal(u,v) for u,v in zip(p,q)) or not np.array_equal(x,y):
        raise ValueError('Motion features or decisions changed')
    n = 0
    for (i,u,h),(j,v,g) in zip(baseline,patches):
        if (not torch.equal(i,j) or not torch.equal(u,v)
            or not np.allclose([h[k] for k in ('debit','delivered','outside')],
                               [g[k] for k in ('debit','delivered','outside')],rtol=1.e-5,atol=1.e-5)):
            raise ValueError('Transfer mismatch')
        n += len(u)
    return n


def frame(d,model,models,i,flip):
    pose = m.fp.tr.fc.planar(d.pack['prev2cur'][i].numpy())
    dt = d.times[i]-d.times[i-1]
    if d.pack['scenes'][i]!=d.pack['scenes'][i-1]:
        raise ValueError('Missing visual history')
    old = vision(d.pack,i-1,model)
    a = sparse.prepare(m.tp.normalized(old[0]),*old[1:])
    b = small.prepare(*old)
    sparse.compare(a,(b.shape,b.peak,b.xy))
    previous = b.shape,b.peak
    del old,a,b
    inputs = vision(d.pack,i,model)
    # Count the temporary shortlist outside the paired timing interval.
    shortlist = int((m.tp.normalized(inputs[0])[...,4].amax(2)>=1./19).sum())
    # Warm both variants on each anchor before alternating the order.
    for compact in (False,True):
        propose(inputs,previous,pose,dt,'short',models,compact)
    for r,mode in enumerate(prop.ARMS):
        outputs,times = {},{}
        for compact in ((True,False) if (r+flip)%2 else (False,True)):
            outputs[compact],times[compact] = propose(inputs,previous,pose,dt,mode,models,compact)
        verified = verify(outputs[False],outputs[True])
        (_,_,xy),p,gate,patches = outputs[True]
        for compact in (False,True):
            yield (mode,'compact' if compact else 'dense',len(xy),len(p.permit),verified,shortlist,
                   max(len(q[1]) for q in patches),
                   *gate.sum(0),*[q[2]['debit'] for q in patches],*times[compact])
        del outputs,patches


@torch.inference_mode()
def run(output,trained):
    if output.exists():
        raise FileExistsError(output)
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,ev.__file__,small.__file__)}
    d = fit.inputs()
    rows = []
    for s in (0,1):
        for fold in m.FOLDS:
            model,head,fitting,held,anchors,sources = fit.restore(d,s,fold)
            folder = trained/f'{fold}_{s}'
            models = ev.heads(d,folder,fold,s,fitting,held,anchors,sources)
            inputs.update(sources)
            inputs[str(folder/'gates.json')] = stats.digest(folder/'gates.json')
            for j,scene in enumerate(held):
                idx = [d.ids[q] for q in sorted(d.anchors) if d.pack['scenes'][d.ids[q]]==scene]
                for r,i in enumerate((idx[0],idx[-1])):
                    if i in anchors:
                        raise ValueError('Fit anchor scored as held')
                    rows.extend((s,fold,scene,i,*result) for result in frame(d,model,models,i,j+r+s))
            print('equivalent',s,fold,len(rows),flush=True)
    timing = defaultdict(list)
    for r in rows:
        timing[r[4],r[5]].append(r[-len(TIMES):])
    summary = []
    for key,values in sorted(timing.items()):
        if len(values)!=24:
            raise ValueError('Expected 24 paired samples')
        for name,x in zip(TIMES,np.asarray(values).T):
            summary.append((*key,name,len(x),x.mean(),np.median(x),np.percentile(x,90),x.max()))
    output.mkdir(parents=True)
    stats.write(output/'observed.csv',('seed','fold','scene','anchor','policy','execution','pillars',
           'groups','output_columns','shortlisted','widest_output','accepted_05','accepted_10',
           'debit_05','debit_10',*TIMES),rows)
    stats.write(output/'timing.csv',('policy','execution','stage','n','mean','median','p90','maximum'),summary)
    checks = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in output.iterdir()},
        threads=torch.get_num_threads(),torch=str(torch.__version__),n_frames=24,policies=list(prop.ARMS),
        matched_columns=sum(r[8] for r in rows if r[5]=='compact'),
        matched_pillars=sum(r[6] for r in rows if r[5]=='compact' and r[4]=='short'),
        posterior_buffer_bytes=dict(dense=200*200*16*18*4,strip=8*200*16*18*4,
                                  max_selected=max(r[6] for r in rows)*16*18*4,
                                  max_shortlisted=max(r[9] for r in rows)*16*18*4,
                                  max_output=max(r[10] for r in rows)*16*18*4))
    (output/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v182/compact'))
    cli.add_argument('--fit',type=Path,default=Path('experiment_reports/v182/fit'))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    run(args.out,args.fit)
