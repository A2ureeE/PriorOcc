"""Compare the predicted replay cost to actual R50 parameter gradients, on training data."""
from argparse import ArgumentParser
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import replay_v204 as r, probe_readout_v187 as probe

run,t,views = probe.run,probe.run.train,probe.base


def vjp(net,images,dy):
    encoded = net.encode(images,return_scales=False)
    params = list(net.parameters())
    gradients = torch.autograd.grad(encoded,params,grad_outputs=dy)
    return encoded.detach(),torch.cat([g.detach().flatten() for g in gradients])


def all_dots(g):
    if len(g)!=6 or g.ndim!=2:
        raise ValueError('Expected six parameter gradients')
    moment = torch.zeros(6,6,dtype=torch.float64)
    for block in g.split(131072,dim=1):
        d = block.double()
        moment.addmm_(d,d.T)
    return moment


def true_gram(encoder,x,grad,f,check):
    if encoder.training:
        raise ValueError('Need independent cameras')
    values = torch.empty(6,sum(p.numel() for p in encoder.parameters()))
    stop = sum(p.numel() for n,p in encoder.named_parameters()
               if n.startswith(('stem.','layer1.','layer2.')))
    delta = []
    for i in range(6):
        feature,g = vjp(encoder,x[i:i+1],grad[i:i+1])
        values[i].copy_(g)
        delta.append(float((feature-f[i:i+1]).norm()/f[i:i+1].norm().clamp_min(1.e-9)))
        del feature,g
    error = None
    if check:
        _,g = vjp(encoder,x,grad)
        error = float((values.sum(0)-g).norm()/g.norm().clamp_min(1.e-9))
    front = all_dots(values[:,:stop])
    other = all_dots(values[:,stop:])
    return dict(front=front,other=other,all=front+other),max(delta),error


def design(estimate,reference):
    """Integrate over three coin flips and all random pairings, with no Monte Carlo error."""
    p = torch.arange(6)[None]
    groups = torch.tensor(r.GROUPS)
    def risk(pairs,prob):
        return float(r.pair_risk(reference[None],pairs,prob).mean())
    pairs = groups[None]
    norms = estimate.diagonal().clamp_min(0.).sqrt()[pairs]
    a,b = norms.unbind(-1)
    prob = torch.where(a+b>0,a/(a+b).clamp_min(1.e-30),.5).clamp(r.LIMIT,1-r.LIMIT)
    rows = dict(uniform=risk(pairs,torch.full_like(prob,.5)),magnitude=risk(pairs,prob))
    for mode,m in (('paired',estimate),('misaligned',estimate),('oracle',reference)):
        i,v = r.policy(m[None],p,groups,'paired' if mode=='oracle' else mode)
        rows[mode] = risk(i[:,None],v[:,None])
    if not all(torch.isfinite(torch.tensor(list(rows.values())))) or min(rows.values())<-.00001:
        raise ValueError('Invalid expected gradient error')
    return rows


def capture(core,batch):
    bank = {}
    def f(frame,train):
        mask = core.active_mask
        images = views.reflect(frame.rgb,mask)
        with torch.no_grad():
            features = core.encoder.encode(images,return_scales=False)
        if train:
            features.requires_grad_()
            bank.update(f=features,x=images)
        return core.spatial.forward_frame(views.reflect(features,mask),None,frame.points,
                                         batch_size=len(images)//6,return_aux=train)
    original = core._frame
    core._frame = f
    try:
        result = core.train_step(batch)
        grad, = torch.autograd.grad(result['loss'],bank['f'])
    finally:
        core._frame = original
    return bank['x'],bank['f'].detach(),grad,result['log_vars']


def summarize(rows):
    data = {}
    for key in ('front','other','all'):
        norms = sum(v['energy'][key] for v in rows)
        total = {m:sum(v['risks'][key][m] for v in rows) for m in rows[0]['risks'][key]}
        count = {m:sum(v['risks'][key][m]<v['risks'][key]['uniform'] for v in rows) for m in total}
        compared = {m:sum(v['risks'][key][m]<v['risks'][key]['magnitude'] for v in rows) for m in total}
        data[key] = dict(energy=norms,ratio_to_uniform={m:v/total['uniform'] for m,v in total.items()},
                         ratio_to_gradient_energy={m:v/norms for m,v in total.items()},
                         wins_vs_uniform=count,wins_vs_magnitude=compared)
    return data


def main(args):
    if torch.cuda.is_available() or args.out.exists():
        raise ValueError('Use CPU and a fresh path')
    torch.set_num_threads(1)
    pack,origins,data,_ = run.base.load_data()
    run.check_reference(origins,data)
    outputs = []
    # Repeat multiple batches at the same warm initialization. Do not step weights,
    # leak evaluation gradients into policies or update BN between batches.
    for seed in args.seeds:
        batches = t.batches(data.ids,seed,0)
        for group in range(args.batches):
            ids = batches[group]
            core = probe.initialize(views,origins[seed],seed,data,'reflect',True)
            torch.manual_seed(631+seed)
            for earlier in batches[:group]:
                for idx in earlier:
                    core.visits[data.rows[idx]['token']] = 1
            batch = data.batch(ids)
            x,feat,grad,loss = capture(core,batch)
            proxies = r.proxy(feat,grad).double()
            del batch
            for j,idx in enumerate(ids):
                slot = slice(j*6,j*6+6)
                actual,delta,err = true_gram(core.encoder,x[slot],grad[slot],feat[slot],j==0)
                if delta>.001 or (err is not None and err>.02):
                    raise ValueError(f'Gradient identity failed: {delta} {err}')
                risks = {key:design(proxies[j],value) for key,value in actual.items()}
                outputs.append(dict(seed=seed,batch=group,index=idx,scene=pack['scenes'][idx],
                    losses=loss,feature_delta=delta,gradient_delta=err,
                    proxy=proxies[j].tolist(),actual={k:v.tolist() for k,v in actual.items()},
                    energy={k:float(v.sum()) for k,v in actual.items()},risks=risks))
                print('Verified',seed,group,idx,err,risks['all'],flush=True)
            del core,x,feat,grad
            gc.collect()
    summary = summarize(outputs)
    info = dict(torch=str(torch.__version__),precision='FP32 CPU',rows=outputs,summary=summary,
                manifest=t.ar.digest(t.ar.MANIFEST),code=t.ar.digest(Path(__file__)),
                policy=t.ar.digest(Path(r.__file__)),seeds=args.seeds,batches=args.batches)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:
        json.dump(info,f,allow_nan=False,indent=2)
        f.write('\n')
    print(summary['all'],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--batches',type=int,choices=range(1,13),default=4)
    p.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=[0,1])
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
