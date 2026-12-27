"""Check the three projected scores on identical real RGB windows before fitting."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_causal_camera as run, protocol_v177 as spec
from tools.eval.probe_v166 import digest


def probe(seed,origin,data,ids,mode):
    train = run.train
    torch.manual_seed(seed)
    core = spec.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
    core.spatial.load_state_dict(torch.load(origin[0],map_location='cpu',weights_only=True),strict=True)
    path = train.fp.PathHead.restore('fixed_flux',origin[2]['routes']['fixed_flux'])
    core.head.load_state_dict(path.state_dict(),strict=True)
    core.weights.copy_(data.weights)
    core.projector = data
    core.train()
    core.configure(mode,seed)
    if len(ids)>1:
        core.encoder.requires_grad_(False)
    torch.manual_seed(631+seed)
    batch = data.batch(ids)
    measures = {}
    def audit(inputs,t,y,dp,aux,previous):
        results = spec.Student._losses(core,inputs,t,y,dp,aux,previous)
        vis,_,u,v,_ = aux['joint']
        params = dp,vis,u,v
        gradients = torch.autograd.grad(results['loss_'+mode],params,retain_graph=True)
        if not all(torch.isfinite(g).all() and g.norm()>0 for g in gradients):
            raise ValueError('Missing probability or assignment gradients')
        measures.update(geometry=float(results['loss_cut_geometry'].detach()),
                        class_gradient_norms=[float(g.norm()) for g in gradients],
                        latent=[digest(q.detach()) for q in (y,dp,vis,u,v)])
        return results
    core._losses = audit
    result = core.train_step(batch)
    result['loss'].backward()
    norms = train.norms(core)
    if min(norms[int(len(ids)>1):])<=0 or not torch.isfinite(torch.tensor(norms)).all():
        raise ValueError('Missing network gradients')
    print(seed,mode,len(ids),result['log_vars']['loss_'+mode],norms[1:4],flush=True)
    return dict(seed=seed,mode=mode,ids=ids,norms=norms,log=result['log_vars'],
                final_rng=digest(torch.get_rng_state()),**measures)


def run_all(out,size):
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Expected a fresh CPU probe')
    torch.set_num_threads(1)
    _,origin,data,_ = run.base.load_data()
    run.check_reference(origin,data)
    _,meta = run.identity('v177')
    records = []
    for seed in (0,1):
        ids = run.train.batches(data.ids,seed,0)[0][:size]
        trials = []
        for mode in spec.ARMS:
            record = probe(seed,origin[seed],data,ids,mode)
            if trials and any(trials[0][k]!=record[k] for k in ('latent','geometry','final_rng')):
                raise ValueError('Unexpected initialization or geometry score change')
            if trials and trials[0]['class_gradient_norms']==record['class_gradient_norms']:
                raise ValueError('No sensitivity to the control')
            trials.append(record)
            gc.collect()
        records.extend(trials)
    out.write_text(json.dumps(dict(initialization=meta,full_encoder=size==1,rows=records),indent=2,
                          allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--batch',type=int,choices=(1,4),default=1)
    args = cli.parse_args()
    run_all(args.out,args.batch)
