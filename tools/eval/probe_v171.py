"""CPU, real RGB. Audit train-time gradients, budget invariants and cold starts."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_matched_student as matched, protocol_v171 as spec
from tools.eval.probe_v166 import digest

train = matched.train
memory = spec.memory


def build(seed,origin,data):
    ckpt,_,meta = origin
    torch.manual_seed(seed)
    model = spec.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
    model.spatial.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    prior = train.fp.PathHead.restore('fixed_flux',meta['routes']['fixed_flux'])
    model.head.load_state_dict(prior.state_dict(),strict=True)
    model.weights.copy_(data.weights)
    model.projector = data
    return model.train()


def capture(table,original):
    def patched(instance,q,mass,pixel,count,bins,xyz):
        if not (torch.is_grad_enabled() and q.requires_grad and mass.requires_grad
                and not instance.volume.requires_grad and not xyz.requires_grad):
            raise ValueError('Expected a differentiable current lift and frozen previous state')
        out = original(instance,q,mass,pixel,count,bins,xyz)
        with torch.no_grad():
            r,v = instance.gather(pixel,xyz)
            pool = memory.reassign(q,mass,pixel,count,bins,r,v,'pooled')
            def distance(a,b):
                return float(((a-b).abs().sum(1)*mass).sum()/(2*mass.sum()))
            diff = (out.double()-pool.double())*mass.double()[:,None]
            delta = float(memory.aggregate(diff,pixel,count).abs().max())
            drift = float((out.sum(1)-q.sum(1)).abs().max())
            moved = distance(q,out)
            if (out.min()<-1.e-6 or drift>1.e-6 or not torch.isfinite(out).all()
                    or instance.mode=='trade' and delta>1.e-6
                    or (instance.mode!='erased')!=(moved>0)):
                raise ValueError(('Degenerate projection',delta,drift,moved))
            table.update(q=digest(q),depth=digest(mass),old=digest(instance.volume),
                         current_sites=len(pixel),valid=int(v.sum()),changed=moved,
                         conditional_error=drift,distance_to_pool=distance(out,pool),
                         per_pixel_class_diff_to_pool=delta)
        return out
    return patched


def probe(seed,origin,data,ids,arm):
    model = build(seed,origin,data)
    if len(ids)>1:
        model.encoder.requires_grad_(False)
    model.configure('trade' if arm=='erased' else arm,seed)
    model.set_history(arm)
    torch.manual_seed(631+seed)
    table = {}
    with patch.object(memory.History,'at_sites',capture(table,memory.History.at_sites)):
        res = model.train_step(data.batch(ids))
        res['loss'].backward()
    grads = train.norms(model)
    if (not table or hasattr(model.spatial,'live_transform') or model.pending is not None
            or not torch.isfinite(torch.tensor(grads)).all() or min(grads[int(len(ids)>1):])<=0):
        raise ValueError('Missing gradient or state leakage')
    print(seed,arm,len(ids),table['changed'],table['per_pixel_class_diff_to_pool'],flush=True)
    return dict(arm=arm,seed=seed,ids=ids,norms=grads,log=res['log_vars'],
                final_rng=digest(torch.get_rng_state()),**table)


def run(args):
    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    _,origins,training,_ = matched.load_data()
    matched.verify_reference('v166',origins,training)
    _,details = matched.setup('v171')
    rows = []
    for seed in args.seeds:
        base = None
        ids = train.batches(training.ids,seed,0)[0][:args.batch]
        for arm in args.modes:
            item = probe(seed,origins[seed],training,ids,arm)
            if base is not None and any(item[k]!=base[k] for k in ('final_rng','ids','q','depth','old')):
                raise ValueError('Protocol changed original evidence or random draws')
            base = item
            rows.append(item)
            gc.collect()
    with args.out.open('x') as out:
        json.dump(dict(full_encoder=args.batch==1,sources=details,rows=rows),out,indent=2,allow_nan=False)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,choices=(0,1),nargs='+',default=(0,1))
    p.add_argument('--batch',type=int,choices=(1,4),default=1)
    p.add_argument('--modes',nargs='+',choices=('erased',*spec.ARMS),default=('erased',*spec.ARMS))
    run(p.parse_args())
