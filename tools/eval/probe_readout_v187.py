"""Paired network probe for a zero-initialized additional readout."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_causal_camera as run, protocol_v150 as base
from tools.eval.probe_v166 import digest


def initialize(spec,source,seed,data,arm,full):
    t = run.train
    torch.manual_seed(seed)
    core = spec.Student(t.BASE_MODEL,t.ar.BACKBONE,samples=t.SAMPLES)
    core.spatial.load_state_dict(torch.load(source[0],map_location='cpu',weights_only=True),strict=True)
    head = t.fp.PathHead.restore('fixed_flux',source[2]['routes']['fixed_flux'])
    core.head.load_state_dict(head.state_dict(),strict=True)
    core.weights.copy_(data.weights)
    core.projector = data
    if not full:
        core.encoder.requires_grad_(False)
    core.train()
    core.configure(arm,seed)
    return core


def trial(spec,seed,source,data,ids,arm,old=None):
    core = initialize(spec,source,seed,data,arm,len(ids)==1)
    initial = {k:digest(p.detach()) for k,p in core.named_parameters()}
    extra = {} if old is None else {k:p for k,p in core.named_parameters() if k not in old}
    if old is not None:
        if (not extra or any(initial.get(k)!=v for k,v in old.items()) or
                any(p.count_nonzero() for p in extra.values())):
            raise ValueError('Unexpected nonzero or mismatched initialization')
        if not set(extra.values()).issubset(set(core.head.parameters())):
            raise ValueError('Missed optimizer group')
    captured = []
    frame = core._frame
    def read(inputs,train):
        result = frame(inputs,train)
        captured.append([digest(v.detach()) for v in result[:2]])
        return result
    core._frame = read
    torch.manual_seed(631+seed)
    batch = data.batch(ids)
    result = core.train_step(batch)
    result['loss'].backward()
    norms = run.train.norms(core)
    if min(norms[int(len(ids)>1):])<=0 or not torch.isfinite(torch.tensor(norms)).all():
        raise ValueError('Missing standard training gradients')
    grads = {}
    for name,param in extra.items():
        g = param.grad
        if g is None or not torch.isfinite(g).all() or g.norm()<=0:
            raise ValueError('Missing readout gradient')
        grads[name] = dict(norm=float(g.norm()),sha=digest(g),numel=g.numel())
        with torch.no_grad():
            param.copy_(-.003*g.sign())
    row = dict(seed=seed,mode=arm,ids=ids,frames=captured,loss=result['log_vars']['loss'],
               rng=digest(torch.get_rng_state()),norms=norms,additional=grads)
    if extra:
        t = run.train
        net = spec.Student(t.BASE_MODEL,t.ar.BACKBONE,samples=t.SAMPLES)
        net.load_state_dict(core.state_dict(),strict=True)
        net.configure(arm,seed)
        net.eval()
        for name,p in extra.items():
            torch.testing.assert_close(net.state_dict()[name],p,atol=0,rtol=0)
    print(seed,arm,len(ids),row['loss'],[round(g['norm'],6) for g in grads.values()],flush=True)
    return row,initial


def main(args):
    if torch.cuda.is_available() or args.out.exists():
        raise ValueError('Use a clean CPU process and new result')
    torch.set_num_threads(1)
    spec,identity = run.identity(args.experiment)
    _,origins,data,_ = run.base.load_data()
    run.check_reference(origins,data)
    rows = []
    for seed in (0,1):
        ids = run.train.batches(data.ids,seed,0)[0][:args.batch]
        control,old = trial(base,seed,origins[seed],data,ids,'reflect')
        rows.append(control)
        unique = set()
        for arm in spec.ARMS:
            gc.collect()
            r,_ = trial(spec,seed,origins[seed],data,ids,arm,old)
            if any(r[k]!=control[k] for k in ('frames','loss','rng')):
                raise ValueError('Initial observations, loss or draws changed')
            torch.testing.assert_close(torch.tensor(r['norms']),torch.tensor(control['norms']))
            unique.add(tuple(g['sha'] for g in r['additional'].values()))
            rows.append(r)
        if len(unique)!=len(spec.ARMS):
            raise ValueError('No gradient sensitivity to the assigned arms')
    args.out.write_text(json.dumps(dict(initialization=identity,full_encoder=args.batch==1,rows=rows),
                                   indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('experiment')
    cli.add_argument('--batch',type=int,choices=(1,4),default=1)
    cli.add_argument('--out',type=Path,required=True)
    main(cli.parse_args())
