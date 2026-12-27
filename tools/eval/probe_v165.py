"""Audit the six-scene training supervision and isolate its real-window gradients."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import json
import platform
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_matched_student as matched, protocol_v165 as motion


def gradient(v,y,model):
    h = model.head
    lifter = model.spatial.lifter
    modules = [lifter.s_vis,lifter.u_head,lifter.v_head]
    n = [len(list(m.parameters())) for m in modules]
    values = torch.autograd.grad(v,(y,h.routes,h.occupancy.routes,h.agreement,h.direction,
        h.bias,h.occupancy.bias,*(p for m in modules for p in m.parameters())),
        retain_graph=True,allow_unused=True)
    if any(t is not None and not t.isfinite().all() for t in values):
        raise ValueError('Nonfinite gradient')
    if values[5] is not None or values[6] is not None:
        raise ValueError('A shared bias is on the exchange gradient path')
    stats = dict(zip(('volume','flux','dual','agreement','direction'),
                     (0. if z is None else float(z.norm()) for z in values[:5])))
    pos = 7
    for name,length in zip(('prior','u','v'),n):
        stats[name] = sum(float(z.square().sum()) for z in values[pos:pos+length] if z is not None)**.5
        pos += length
    return values[0],stats


def check(model,bank,token,head,y,previous,maps,plan,base,paired):
    alt = bank.plan([token],'unpaired')
    if not all(torch.equal(getattr(plan,x),getattr(alt,x)) for x in ('sites','weights','lengths')):
        raise ValueError('Mismatched queries')
    rng = torch.random.get_rng_state()
    unpaired = motion.loss(head,y,previous,maps,alt)
    if not torch.equal(rng,torch.random.get_rng_state()):
        raise ValueError('Extra randomness')
    p,stats = gradient(paired,y,model)
    u,control = gradient(unpaired,y,model)
    r, = torch.autograd.grad(base,y,retain_graph=True)
    return dict(sites=len(plan.sites),groups=len(plan.lengths)//2,edges=len(plan.edges),
                changed=int((alt.edges[:,0]!=alt.edges[:,1]).sum()),base=float(base.detach()),
                paired=float(paired.detach()),unpaired=float(unpaired.detach()),base_norm=float(r.norm()),
                diff=float((p-u).norm()),cosine=float(torch.nn.functional.cosine_similarity(
                    p.flatten(),r.flatten(),dim=0)),
                **{'paired_'+k:v for k,v in stats.items()},
                **{'unpaired_'+k:v for k,v in control.items()})


def choices(pack,data):
    """First anchor with an alternative per scene; two edge cases in total."""
    by_scene = {}
    controls = {}
    for i in data.ids:
        group = data.pair_bank.windows[data.rows[i]['token']]
        if any(len(gs)>1 for gs in group.values()):
            by_scene.setdefault(pack['scenes'][i],i)
        else:
            controls.setdefault('singleton' if group else 'empty',i)
    if len(by_scene)!=6 or len(controls)!=2:
        raise ValueError('Unexpected support for probes')
    return [('mixed',i) for i in by_scene.values()]+list(controls.items())


def probe(pack,origin,data,seed):
    train = matched.train
    ck,route,config = origin[seed]
    net = motion.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
    state = torch.load(ck,map_location='cpu',weights_only=True)
    net.head.load_state_dict(train.fp.PathHead.restore('fixed_flux',config['routes']['fixed_flux']).state_dict())
    net.encoder.requires_grad_(False)
    net.projector = data
    net.weights.copy_(data.weights)
    for case,i in choices(pack,data):
        scene,token = pack['scenes'][i],data.rows[i]['token']
        net.spatial.load_state_dict(state)
        net.train()
        net.configure('paired',seed)
        torch.manual_seed(631+seed)
        net.zero_grad(set_to_none=True)
        record = []
        net.monitor = lambda *args:record.append(check(net,data.pair_bank,token,*args))
        output = net.train_step(data.batch([i]))
        output['loss'].backward()
        item, = record
        if not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
            raise ValueError('Invalid end-to-end gradient')
        if case=='mixed':
            if min(item['diff'],item['paired_prior'],item['paired_flux'],item['paired_dual'])<=0.:
                raise ValueError('Disconnected exchange loss')
        elif item['diff']!=0. or item['paired']!=item['unpaired']:
            raise ValueError('Singleton and empty windows must agree')
        if (item['paired']!=output['log_vars']['loss_exchange'] or net._pair_tokens is not None
           or net._aux is not None or net.active_mask is not None):
            raise ValueError('Unexpected training state')
        print(seed,case,i,'paired',round(item['paired'],7),'control',round(item['unpaired'],7),
              'diff',round(item['diff'],7),flush=True)
        yield dict(seed=seed,case=case,scene=scene,anchor=i,checkpoint=train.digest(ck),
                   route=train.digest(route),**item)
        del output


def run(out,seeds):
    start = time.monotonic()
    torch.set_num_threads(1)
    np.random.seed(165)
    torch.manual_seed(165)
    spec,details = matched.setup('v165')
    pack,origin,data,_ = matched.load_data()
    ready = time.monotonic()
    matched.attach_supervision(spec,data,pack,details)
    attached = time.monotonic()-ready
    bank,rows = motion.targets.collect(data,pack,record=True)
    if bank.sha256!=data.pair_sha256 or details['pair_sha256']!=bank.sha256 or data.teacher_sha256 is not None:
        raise ValueError('Training and audit tables differ')
    out.mkdir(parents=True,exist_ok=False)
    save = matched.report.write
    save(out/'windows.csv',rows)
    summary = defaultdict(Counter)
    for row in rows:
        summary[row['step'],row['cls']].update({k:row[k] for k in ('alternatives',*motion.targets.FIELDS)})
    save(out/'support.csv',[dict(step=k,cls=c,**values) for (k,c),values in sorted(summary.items())])
    # Check operator count, support, per-side weights and exact arm equality
    # on real 4-window batches, including the final 2-window remainder.
    audits = []
    for seed in seeds:
        for epoch in range(6):
            support = edges = 0
            a_mass = b_mass = 0.
            max_sites = 0
            for ids in matched.train.batches(data.ids,seed,epoch):
                tokens = [data.rows[i]['token'] for i in ids]
                a,b = [bank.plan(tokens,m) for m in motion.ARMS]
                for key in ('sites','weights','lengths'):
                    if not torch.equal(getattr(a,key),getattr(b,key)):
                        raise ValueError('Plan mismatch')
                if not a.chunks==b.chunks or len(a.edges)!=len(b.edges):
                    raise ValueError('Unequal compute')
                for j in (0,1):
                    masses = [torch.zeros(len(x.lengths)//2,dtype=torch.float64)
                              .scatter_add_(0,x.edges[:,j],x.weights.double()) for x in (a,b)]
                    if not torch.equal(*masses):
                        raise ValueError('Unequal marginal group weights')
                if len(a.sites):
                    bi,step,site,c = a.sites.numpy().T
                    gt = np.empty(len(site),np.int64)
                    for j,i in enumerate(ids):
                        sub = bi==j
                        gt[sub] = data.rows[i]['gt'].numpy().reshape(5,-1)[step[sub],site[sub]]
                        if not data.rows[i]['mask'].numpy().reshape(5,-1)[step[sub],site[sub]].all():
                            raise ValueError('Invisible label')
                    side = np.repeat(np.arange(len(a.lengths))%2,a.lengths.numpy())
                    if not np.array_equal(gt,np.where(side==0,c,17)):
                        raise ValueError('Incorrect support label')
                support += len(a.sites)
                max_sites = max(max_sites,len(a.sites))
                edges += len(a.edges)
                a_mass += float(a.weights.double().sum())*len(ids)/len(data.ids)
                b_mass += float(b.weights.double().sum())*len(ids)/len(data.ids)
            max_err = max(abs(a_mass-8/85),abs(b_mass-8/85))
            if max_err>1.e-8:
                raise ValueError('Unexpected full-epoch weight')
            audits.append(dict(seed=seed,epoch=epoch+1,queries=support,max_batch=max_sites,
                               comparisons=edges,paired_weight=a_mass,unpaired_weight=b_mass))
    save(out/'budgets.csv',audits)
    print('Support',bank.total,'sha',bank.sha256,'extra',attached,flush=True)
    gradients = []
    for seed in seeds:
        gradients.extend(probe(pack,origin,data,seed))
    save(out/'gradients.csv',gradients)
    files = [Path(__file__),Path('tests/test_pairs_v165.py'),
             *sorted(out.glob('*.csv'))]
    info = dict(created=datetime.now(timezone.utc).isoformat(),args=sys.argv,seeds=seeds,
                arms=spec.ARMS,cpu_threads=torch.get_num_threads(),python=platform.python_version(),
                torch=str(torch.__version__),numpy=np.__version__,inputs=matched.digest(matched.train.ar.MANIFEST),
                backbone=matched.digest(matched.train.ar.BACKBONE),source=bank.origin,run=details,
                n=len(data.ids),scenes=sorted({pack['scenes'][i] for i in data.ids}),
                seconds=time.monotonic()-start,attach_seconds=attached,
                peak_cpu_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                sha256={str(p):matched.digest(p) for p in files})
    with (out/'manifest.json').open('x') as f:
        json.dump(info,f,indent=2,allow_nan=False)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v165_audit'))
    cli.add_argument('--seeds',type=int,nargs='+',default=[0,1])
    args = cli.parse_args()
    run(args.out,args.seeds)
