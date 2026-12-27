"""Verify physical support and trainability before the expensive registered comparisons."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import student_v200 as s, probe_readout_v187 as probe

run,t,ar,b = probe.run,probe.run.train,s.ar,s.b


def same_cost(core,batch):
    """Reproduce core losses exactly at identical rays and consumed random numbers."""
    x = ar.adapter.prepare_inputs(batch,'cpu',training=True)
    target = ar.adapter.prepare_targets(batch,core.projector,'cpu')
    points = x.current.points
    anchor = points[:,:,:1,:1]
    delta_x = (points[:,:,:1,1:2]-anchor)*.25
    delta_y = ((points[:,:,1:2,:1]-anchor)*.25).expand(-1,-1,16,-1,-1)
    with torch.no_grad():
        core.spatial.eval()
        previous = core._frame(x.previous,False)[0]
        core.spatial.train()
        y,dp,aux,_ = core._frame(x.current,True)
        state = torch.get_rng_state()
        a = core._losses(x,target,y,dp,aux,previous)
        final = torch.get_rng_state()
        torch.set_rng_state(state)
        z = s.matched_loss(core,x,(points,delta_x,delta_y),target,y,dp,aux,previous)
        if not torch.equal(torch.get_rng_state(),final) or set(a)!=set(z):
            raise ValueError('Changed temporal samples or objective')
        for k,v in a.items():
            torch.testing.assert_close(v,z[k],atol=0,rtol=0)
    return {k:float(v) for k,v in a.items()}


def check_blind_frames(ds):
    ids = [ds.ids[j] for j in (0,1,2,3)]
    batch = ds.batch(ids)
    x,geo = s.angular_inputs(batch,ds.grid,'cpu',False)
    if x.history_rows!=(1,2,3) or len(x.previous.rgb)!=18 or len(x.current.rgb)!=24:
        raise ValueError('Cold observations entered the encoder')
    torch.testing.assert_close(x.previous.points,x.current.points[:18],rtol=0,atol=0)
    torch.testing.assert_close(x.previous.rgb,x.current.rgb[:18],rtol=0,atol=0)
    if geo[0] is not x.current.points:
        raise ValueError('Observation rays changed')


def main(args):
    if torch.cuda.is_available() or args.out.exists():
        raise ValueError('Expected clean CPU trial')
    torch.set_num_threads(1)
    pack,origins,data,_ = run.base.load_data()
    run.check_reference(origins,data)
    _,signature = s.frames.files(verify=True)
    ids = t.batches(data.ids,0,0)[0]
    control = probe.initialize(probe.base,origins[0],0,data,'reflect',False)
    loss = same_cost(control,data.batch(ids[:1]))
    print('Core equality',loss,flush=True)
    del control,data
    results = []
    for i,grid in enumerate(s.frames.GRIDS):
        reverse = i%2==0
        ds = s.frames.Windows(pack,'train',grid,reverse,verify=False)
        core = probe.initialize(s,origins[0],0,ds,ds.policy,args.batch==1)
        chosen = ids[:args.batch]
        batch = ds.batch(chosen)
        torch.manual_seed(631)
        output = core.train_step(batch)
        output['loss'].backward()
        norms = t.norms(core)
        if (not torch.isfinite(torch.tensor(norms)).all() or min(norms[int(args.batch>1):])<=0
                or output['num_samples']!=args.batch):
            raise ValueError('Disconnected branch')
        row = dict(arm=ds.policy,norms=norms,losses=output['log_vars'],ids=chosen)
        results.append(row)
        print('Training',ds.policy,output['log_vars']['loss'],flush=True)
        del ds,core,batch,output
        gc.collect()
        check_blind_frames(s.frames.Windows(pack,'test',grid,reverse,verify=False))
    if len({r['losses']['loss'] for r in results})!=len(results):
        raise ValueError('No sensitivity to the selected raster')
    source = {Path(v.__file__).name:ar.digest(Path(v.__file__)) for v in (s,s.frames,s.rays,ar.core,s.views)}
    args.out.write_text(json.dumps(dict(source=source,inputs=signature,batch=args.batch,equality=loss,
                                         rows=results),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--batch',type=int,default=1,choices=(1,4))
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
