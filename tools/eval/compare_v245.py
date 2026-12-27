"""Retain a ray's joint evidence up to its first observation of space.

Training and deployment call the same observation update. A camera frame is
decoded once. No semantic teacher or target is needed to carry the evidence
forward. The reference implementation here is for measuring mIoU, not FPS.
"""
import gc
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v243 as source, trace_v245 as tr

c,t,f,o = source.c,source.t,source.student.f,source.student.o
require,digest = c.require,c.digest


class Observe:
    def __init__(self,model,origin,mode,factor):
        self.front = source.build(model,origin)
        self.model,self.mode,self.factor = model,mode,factor
        self.prior = getattr(self.front,'prior',None)
        if self.prior is None:
            self.prior = f.load(0).cuda().eval().requires_grad_(False)

    def __call__(self,x,k,e):
        xyz = t.space.frustum(k,e)
        p,_ = t.space.distributions(self.model,x)
        loc,keep = f.labels.cell_indices(xyz)
        z,a = self.prior(x,xyz)
        if self.mode=='roll':
            z,a = z.roll(22,3),a.roll(22,3)
        # Bind the original, pre-compression measure to physical positions.
        field = tr.reduce(o.flatten(p),o.flatten(keep),o.flatten(loc),o.flatten(z),o.flatten(a),
                          self.mode,self.factor).half()
        return self.front(x,k,e),field


@torch.no_grad()
def sample(obs,train,gt,smoke):
    require(train.name=='train','Training anchors only')
    labels,masks = gt
    n = 4 if smoke else 206
    shape = (n,5,t.train.SAMPLES)
    bank = {s:(torch.empty(*shape,4,38,dtype=torch.float16),torch.empty(*shape,dtype=torch.long)) for s in t.SEEDS}
    at = 0
    for j,i in enumerate(train.ids):
        now,field = obs(*c.frame(train,j))
        if j in train.anchors:
            t.mini_scores.validate_step(train.ids,train.scenes,j,4,train.anchors)
            require(j>=2 and train.geometry['gaps'][j].min()>0,'Incomplete history')
            pose = t.get_pose(train.geometry,j)
            maps = torch.stack([t.fp.indices(pose,k,200,200,'cuda').T for k in range(5)]).long()
            for s in t.SEEDS:
                ids,y = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,s)
                ids = ids.cuda()
                votes = t.w.selected_votes(now[None],prev[None],maps[None],ids[None])
                trace = tr.gather(field,old,maps,ids,obs.factor)
                bank[s][0][at].copy_(torch.cat([votes.half(),trace],-1))
                bank[s][1][at].copy_(y)
            at += 1
            if at==n:
                break
        prev,old = now,field
    require(at==n,'Missing observations')
    return bank


def restore(config,device='cuda'):
    head = t.fp.PathHead.restore('fixed_flux',config)
    evidence = tr.Evidence(config['mode'])
    evidence.weight.data.copy_(torch.tensor(config['weight']))
    return head.to(device).eval(),evidence.to(device).eval()


def fit(bank,s,mode,smoke):
    values,labels = (x.cuda() for x in bank)
    head = t.fp.PathHead('flux')
    head.occupancy = t.fp.PathHead('dual')
    mod = tr.Evidence(mode)
    head,mod = head.cuda(),mod.cuda()
    parameters = [*head.parameters(),*mod.parameters()]
    opt = torch.optim.AdamW(parameters,lr=.025,weight_decay=1.e-4,fused=True)
    epochs = [t.train.batches(list(range(len(values))),s,i) for i in range(1 if smoke else 6)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,epochs)))
    losses = []
    for batches in epochs:
        total = []
        for batch in batches:
            ix = torch.tensor(batch,device='cuda')
            samples = values.index_select(0,ix).transpose(0,1).reshape(5,-1,4,38).float()
            y = labels.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            votes = mod(samples[...,:18],samples[...,18:])
            loss = t.w.temporal_loss(head,votes,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            total.append(loss.detach())
        losses.append(torch.stack(total).mean().item())
    config = dict(semantic=head.record(),occupancy=head.occupancy.record(),mode=mode,weight=mod.weight.tolist())
    restored = restore(config)
    for obj,copy in zip([head,mod],restored):
        for k,x in obj.state_dict().items():
            torch.testing.assert_close(x,copy.state_dict()[k],rtol=0,atol=0)
    return restored,dict(seed=s,config=config,losses=losses)


@torch.inference_mode()
def evaluate(out,obs,dev,gt,heads,frozen,smoke):
    require(dev.name=='test','Development frames only')
    labels,masks = gt
    order = list(range(4 if smoke else len(dev.ids)))
    modes = ['static']+[m+str(s) for s in t.SEEDS for m in ('frozen','fitted','no_image_history','no_update')]
    tally = np.zeros((len(modes),len(order),5,18,18),dtype=np.int32)
    old = {s:t.kernel.prepare(h) for s,h in frozen.items()}
    new = {s:t.kernel.prepare(h) for s,(h,m) in heads.items()}
    previous = {}
    for j in order:
        cold = not bool(dev.geometry['gaps'][j,1])
        require(cold==(j==0 or dev.scenes[j]!=dev.scenes[j-1]),'Wrong reset')
        raw,trace = obs(*c.frame(dev,j))
        pose = t.get_pose(dev.geometry,j)
        base = raw.softmax(-1).half().contiguous()
        plain = (base if cold else previous['raw'],base)
        pred = [t.static_labels(raw,pose)]
        for s,(_,mod) in heads.items():
            now = mod.volume(raw,trace,obs.factor)
            pair = (now if cold else previous[s],now)
            pred.extend([t.kernel.predict(pair,pose,old[s],first=cold).cpu().numpy(),
                         t.kernel.predict(pair,pose,new[s],first=cold).cpu().numpy(),
                         t.kernel.predict((now,now),pose,new[s],first=True).cpu().numpy(),
                         t.kernel.predict(plain,pose,new[s],first=cold).cpu().numpy()])
            previous[s] = now
        previous['raw'] = base
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            i = dev.ids[j+k]
            truth,mask = labels[i].numpy(),masks[i].numpy()
            for n,arr in enumerate(pred):
                tally[n,j,k] = t.mini_scores.confusion(truth,mask,arr[k])
    out.mkdir(parents=True)
    metrics = c.summarize(out,tally,dev,order,modes)
    return metrics,c.reference_support(out,modes)


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Fresh experiment required')
    model,frozen = c.models(args.source)
    data,gt = c.observations()
    for mode in args.modes:
        start = time.monotonic()
        out = args.out/mode
        obs = Observe(model,args.origin,mode,args.factor)
        bank = sample(obs,data['train'],gt['train'],args.smoke)
        print(mode,'sample',round(time.monotonic()-start,2),flush=True)
        heads,training = {},{}
        for s in t.SEEDS:
            heads[s],training[s] = fit(bank.pop(s),s,mode,args.smoke)
        seconds = time.monotonic()-start
        print(mode,'fit',round(seconds,2),flush=True)
        metrics,checks = evaluate(out,obs,data['test'],gt['test'],heads,frozen,args.smoke)
        files = [Path(x.__file__) for x in (tr,c,source,t,o,f)]+[f.REPORT,Path(__file__),
                 Path('experiment_reports')/source.ORIGINS[args.origin]/'results.json']
        meta = dict(origin=args.origin,arm=mode,factor=args.factor,geometry='lidar',
                    source=model.signature['checkpoint'],sources={str(p):digest(p) for p in files})
        res = dict(provenance=meta,training=training,smoke=args.smoke,camera=digest(t.cache.REPORT),
                   metrics=metrics,checks=checks,counts=digest(out/'counts.npz'),fit_seconds=seconds,
                   seconds=time.monotonic()-start)
        (out/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        print(mode,round(res['seconds'],1),*[round(np.mean([metrics['fitted'+str(s)][k] for s in t.SEEDS]),4)
              for k in ('now','future_mean','two_seconds')],flush=True)
        gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=tr.MODES,default=tr.MODES)
    p.add_argument('--factor',type=int,default=2,choices=(1,2,4,8))
    p.add_argument('--origin',choices=list(source.ORIGINS),default='geometry')
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
