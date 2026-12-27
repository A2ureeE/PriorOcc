"""Matched, seeded spatial trials on the native 64-channel trunk.

Each arm gets one train-only prior or a blind version of the same interface,
a bounded 2,176-parameter visual adapter, and the v211 temporal retraining.
Each spatial model is assessed with two readout seeds. Frozen-parameter sign
and independence controls isolate reliance on the correspondence itself.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v223 as cmp, lift_v226 as lift

require,digest,t = cmp.require,cmp.digest,cmp.t
EPOCHS = 6
ARMS = ('constant','independent','paired','reverse')
PROBES = ('independent','reverse','symmetric','opposite','none')


def pick(data,idx,device):
    x = torch.stack([data.features[j] for j in idx]).flatten(0,1).to(device)
    k,e = (torch.as_tensor(data.geometry[v][idx],device=device) for v in ('K','lidar'))
    return x,k,e


def supervise(train,targets,idx,device):
    y,v = targets
    return tuple(torch.stack([arr[train.ids[j]] for j in idx]).to(device) for arr in (y,v))


def fit(net,data,targets,seed,smoke=False,device='cuda'):
    require(data.name=='train' and len(data.anchors)==206,'Training split only')
    require(not any(p.requires_grad for n,p in net.named_parameters() if not n.startswith('adapter.')),
            'Only an adapter should be trainable in this probe')
    net.eval()
    idx = sorted(data.anchors)
    counts,w = lift.class_weights(targets,[data.ids[j] for j in idx])
    w = w.to(device)
    opt = torch.optim.AdamW(net.adapter.parameters(),lr=.025,weight_decay=1.e-3)
    orders = [t.train.batches(idx,seed,i) for i in range(EPOCHS)]
    if smoke:
        orders = [orders[0][:3]]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    history = []
    for ep,batches in enumerate(orders):
        start = time.monotonic()
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        terms,gnorm = [],[]
        for batch in batches:
            x,k,p = pick(data,batch,device)
            y,valid = supervise(data,targets,batch,device)
            opt.zero_grad(set_to_none=True)
            raw = net(x,k,p)
            loss = lift.objective(raw,y,valid,w)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(net.adapter.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            terms.append(loss.item())
            gnorm.append(g.item())
            del raw,loss
        require(np.isfinite(terms).all() and min(gnorm)>0,'Invalid update')
        state = net.adapter.params.detach().tanh()
        rec = dict(epoch=ep+1,loss=float(np.mean(terms)),first_loss=terms[0],
                   grad=float(np.mean(gnorm)),rms=state.square().mean().sqrt().item(),
                   seconds=time.monotonic()-start,examples=sum(map(len,batches)),steps=len(batches),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)
        history.append(rec)
        print(net.mode,seed,ep+1,round(rec['seconds'],2),round(rec['loss'],5),
              round(rec['rms'],5),rec['peak_mib'],flush=True)
    return dict(training=history,counts=counts.tolist(),weights=w.cpu().tolist())


def provenance(net,seed,work,smoke):
    return dict(arm=net.mode,support=net.support,spatial_seed=seed,smoke=smoke,checkpoint=digest(work),
                prior=digest(lift.f.WORK/f'front_{seed}.pt'),front=digest(lift.f.REPORT),
                ground=digest(cmp.quick.prior.OUTPUT/'summary.json'),source=net.model.signature['checkpoint'],
                code={Path(p).name:digest(Path(p)) for p in (
                    __file__,lift.__file__,lift.f.__file__,lift.o.__file__,cmp.__file__,
                    cmp.quick.__file__,t.space.__file__,t.__file__)})


class Frame:
    def __init__(self,net,mode):
        self.net,self.mode = net,mode

    def __call__(self,x,k,p):
        return self.net(x,k,p,mode=self.mode)[0]


def probe(root,net,heads,frozen,data,gt,smoke):
    metrics = {}
    for mode in PROBES:
        out = root/('fix_'+mode)
        values,checks = cmp.evaluate(out,Frame(net,mode),data['test'],gt['test'],heads,frozen,smoke)
        record = dict(metrics=values,counts=digest(out/'counts.npz'),mode=mode,base=digest(root/'results.json'),
                      smoke=smoke)
        (out/'results.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        avg = [round(np.mean([values['fitted'+str(s)][k] for s in t.SEEDS]),5)
               for k in ('now','future_mean','two_seconds')]
        metrics[mode] = avg
    print('Frozen',root,metrics,flush=True)


def restore(model,support,arm,seed,weight,checkpoint=None,device='cuda'):
    prior = lift.f.load(seed).requires_grad_(False)
    net = lift.Front(model,prior,support,arm,weight).to(device).eval()
    if checkpoint is not None:
        net.adapter.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    return net


def main(args):
    require(not args.work.exists() and not args.out.exists(),'Use fresh outputs')
    require(len(set(args.seeds))==len(args.seeds) and len(set(args.arms))==len(args.arms),'Duplicate arms')
    model,frozen = cmp.models(args.source)
    data,gt = cmp.observations()
    weight = cmp.train_weight().cuda()
    args.work.mkdir(parents=True)
    for seed in args.seeds:
        original = []
        for arm in args.arms:
            name = f'{arm}_{seed}'
            net = restore(model,args.support,arm,seed,weight)
            if not original:
                with torch.no_grad():
                    x,k,p = cmp.frame(data['train'],2)
                    raw = net(x,k,p)[0]
                    target = cmp.Spatial(model,args.support,weight)(x,k,p)
                    gap = (raw-target).abs().mean().item()
                    require(gap<.001,'Zero-init disturbed the spatial checkpoint')
                    del raw,target
            fit_record = fit(net,data['train'],gt['train'],seed,args.smoke)
            original.append(fit_record['training'][0]['first_loss'])
            require(max(original)-min(original)<1.e-4,'Arms started from different predictions')
            path = args.work/(name+'.pt')
            torch.save(net.adapter.state_dict(),path)
            info = provenance(net,seed,path,args.smoke)
            torch.cuda.empty_cache()
            out = args.out/name
            heads,_ = cmp.run(out,Frame(net,arm),data,gt,frozen,args.smoke,dict(**info,**fit_record))
            if arm=='paired' and not args.no_probes:
                probe(out,net,heads,frozen,data,gt,args.smoke)
            del net,heads
            torch.cuda.empty_cache()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--support',choices=lift.SUPPORT,default='top2')
    p.add_argument('--arms',choices=ARMS,nargs='+',default=ARMS)
    p.add_argument('--seeds',choices=(0,1),nargs='+',type=int,default=[0,1])
    p.add_argument('--no-probes',action='store_true')
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
