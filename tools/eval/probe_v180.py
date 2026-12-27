"""CPU verification of neutral insertion, warm-start gradients, and reloaded nonzero offsets."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_causal_camera as run, protocol_v180 as spec
from tools.eval.probe_v166 import digest


def probe(seed,source,data,ids,mode):
    train = run.train
    torch.manual_seed(seed)
    core = (spec.views.Student if mode=='reflect' else spec.Student)(
        train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
    core.spatial.load_state_dict(torch.load(source[0],map_location='cpu',weights_only=True))
    path = train.fp.PathHead.restore('fixed_flux',source[2]['routes']['fixed_flux'])
    core.head.load_state_dict(path.state_dict(),strict=True)
    core.weights.copy_(data.weights)
    core.projector = data
    core.train()
    core.configure(mode,seed)
    if len(ids)>1:
        core.encoder.requires_grad_(False)
    torch.manual_seed(631+seed)
    batch = data.batch(ids)
    records = []
    old = core._frame

    def record(frame,train):
        result = old(frame,train)
        if hasattr(core.spatial,'live_transform'):
            raise ValueError('Stale frame capture')
        records.append(digest(result[0]))
        return result

    core._frame = record
    result = core.train_step(batch)
    result['loss'].backward()
    norms = train.norms(core)
    if min(norms[int(len(ids)>1):])<=0 or not torch.isfinite(torch.tensor(norms)).all():
        raise ValueError('Disconnected branch')
    row = dict(seed=seed,mode=mode,ids=ids,norms=norms,log=result['log_vars'],frames=records,
               rng=digest(torch.get_rng_state()),parameters=sum(p.numel() for p in core.parameters()))
    if mode!='reflect':
        w = core.head.vertical.kernel
        g = w.grad
        row['kernel_grad'] = digest(g)
        row['kernel_norms'] = g.norm(dim=(0,2)).tolist()
        if len(records)!=2 or g.numel()!=306 or not g.isfinite().all() or min(row['kernel_norms'])<=0:
            raise ValueError('Missing height gradient or detached frame')
        with torch.no_grad():
            w.copy_(-.003*g.sign())
        bare = spec.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
        bare.load_state_dict(core.state_dict(),strict=True)
        torch.testing.assert_close(bare.head.vertical.kernel,w,atol=0,rtol=0)
    print(seed,mode,len(ids),row['log']['loss'],row.get('kernel_norms'),flush=True)
    return row


def main(out,size):
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Expected fresh CPU results')
    torch.set_num_threads(1)
    _,origin,data,_ = run.base.load_data()
    run.check_reference(origin,data)
    _,meta = run.identity('v180')
    records = []
    for seed in (0,1):
        ids = run.train.batches(data.ids,seed,0)[0][:size]
        baseline = probe(seed,origin[seed],data,ids,'reflect')
        records.append(baseline)
        gc.collect()
        for mode in spec.ARMS:
            trial = probe(seed,origin[seed],data,ids,mode)
            if (any(trial[k]!=baseline[k] for k in ('frames','rng')) or
                    trial['parameters']!=baseline['parameters']+306 or
                    any(trial['log'][k]!=v for k,v in baseline['log'].items())):
                raise ValueError('Unexpected change to initial student')
            torch.testing.assert_close(torch.tensor(trial['norms']),torch.tensor(baseline['norms']))
            records.append(trial)
            gc.collect()
        if len({row['kernel_grad'] for row in records[-len(spec.ARMS):]})!=len(spec.ARMS):
            raise ValueError('No gradient sensitivity to controls')
    out.write_text(json.dumps(dict(initialization=meta,full_encoder=size==1,rows=records),
                              indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--batch',type=int,choices=(1,4),default=1)
    args = cli.parse_args()
    main(args.out,args.batch)
