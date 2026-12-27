"""Test the fused kernel against direct torch before measuring end-to-end."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v236 as ref, fast_v238 as fast, audit_v211 as audit

q,c,t,o = ref.q,ref.c,ref.t,ref.o
require,digest = q.require,q.digest


def direct(xyz,p,x,prior,name):
    native = t.space.locations(xyz)
    selected = c.quick.sites(xyz,p,'top2') if name!='native' else native
    active = q.effective(xyz,selected)
    w = torch.zeros_like(p.flatten()).scatter_(0,selected.depth,p.flatten()[selected.depth]).reshape_as(p)
    if name in ('inverse8','spread8','balanced8'):
        z,a = prior(x,xyz)
        plan = o.factorize(p,active,a,z)
        result = q.rule.coarsen(plan,8,name[:-1])
        w = torch.where(active,o.images(result.mass,p.shape),w)
    if name in fast.PLAIN:
        k = int(name[-1])
        slots = torch.full((4224,1),k,dtype=torch.long,device=p.device)
        b = q.rule.integrate(o.flatten(p*active),slots,k)
        w = torch.where(active,o.images(b,p.shape),w)
    ratio = p.flatten()[native.depth].sum()/p.flatten()[selected.depth].sum() if name not in ('top2','native') else 1.
    return o.flatten(w),selected,active,ratio


def check(model,prior,capture,arm,j):
    xyz,p,v,a,h = fast.inputs(model,prior,*capture,arm)
    weights,selected,active,den = direct(xyz,p,capture[0],prior,arm)
    buffer,scale,actual = fast.compact(xyz,p,a,h,arm,True)
    out = fast.scatter(v,buffer,scale)
    target = t.space.pool(selected,o.images(weights,p.shape),v)*den
    delta = (weights-actual).abs()
    rel = delta.sum()/weights.sum()
    bev = (out-target).norm()/target.norm()
    keep = o.flatten(active)
    drift = (q.rule.moments(keep*actual)-q.rule.moments(keep*o.flatten(p))).abs().amax(0)
    raw = model.spatial(out)[0]
    refraw = model.spatial(target)[0]
    changed = (raw.argmax(-1)!=refraw.argmax(-1)).float().mean()
    row = dict(frame=j,arm=arm,atoms=int(buffer[3]),expected=int((weights>0).sum()),
               mass_error=float(drift[0]),moment_error=float(drift[1]),max_diff=float(delta.max()),
               rel=float(rel),bev=float(bev),scale=abs(float(den)-float(1. if scale is None else scale)),
               label_difference=float(changed))
    require(torch.isfinite(out).all() and torch.isfinite(actual).all() and actual.min()>=0.
            and int(buffer[3])==int((actual>0).sum()),'Invalid kernel output')
    return row


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and set(args.modes)<=set(fast.ARMS),'Invalid controls or output')
    model,_ = c.models(args.source)
    prior = ref.f.load(0).cuda()
    data,_ = ref.f.labels.open_train()
    order = (2,17) if args.smoke else sorted(set(q.earlier.select(data,3)+[17]))
    rows = []
    for j in order:
        capture = c.frame(data,j)
        for arm in args.modes:
            row = check(model,prior,capture,arm,j)
            rows.append(row)
            if args.smoke or j==order[0]:
                print(row,flush=True)
    summary = {}
    for name in args.modes:
        group = [row for row in rows if row['arm']==name]
        top = {k:max(row[k] for row in group) for k in group[0] if k not in ('frame','arm')}
        print(name,top,flush=True)
        summary[name] = top
    require(all(x['mass_error']<5.e-6 and x['moment_error']<2.e-4 and x['scale']<1.e-5
                and x['rel']<1.e-4 and x['bev']<.001 and x['label_difference']<1.e-4 for x in rows),
            'Kernel diverged, do not use its speed')
    args.out.mkdir(parents=True)
    path = args.out/'samples.csv'
    audit.write(path,rows)
    files = [Path(__file__),Path(fast.__file__),Path(q.rule.__file__),path,ref.f.REPORT]
    record = dict(maxima=summary,smoke=args.smoke,training_only=True,source=model.signature['checkpoint'],
                  device=torch.cuda.get_device_name(),frames=order,sources={p.name:digest(p) for p in files})
    (args.out/'verified.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=['native','top2','all_restore','plain4','inverse8'])
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
