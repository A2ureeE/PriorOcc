"""Compare the identical matched vehicle assignment under A-only and A+B motion."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import diagnose_v202 as diag
from tools.eval import flow_v202 as flow

outer,fit,m,tp,stats = diag.outer,diag.fit,diag.m,diag.tp,diag.stats
MODES = ('still','short','core','whole','joint','split','reverse','unsigned',
         'short_b','short_b_reverse','short_b_unsigned')
TRACK = fit.audit.INFO
COST = ('groups','matched','matched_prior_pillars','core_conflicts','whole_conflicts','prior_conflicts',
        'core_iterations','whole_iterations','prior_iterations','link_ms','planning_ms','readout_ms')
ACCOUNT = ('a_debit','b_debit','a_net','b_net')


def plans(obs,views,k):
    motion = fit.transfer.plan(obs.now,obs.proposal,k)
    reference = fit.transfer.patch(obs.now,motion,obs.proposal.permit,'forward')
    a,b = views
    core = flow.plan(obs.now,a,k,False)
    whole = flow.plan(obs.now,a,k,True)
    old = flow.plan(obs.old,b,k,True)
    pa,pb = flow.balance(whole,old)
    f = flow.patch(obs.now,whole,'forward')
    q = {s:flow.patch(obs.old,old,s) for s in ('forward','reverse','unsigned')}
    patches = dict(short=(reference,None),core=(flow.patch(obs.now,core,'forward'),None),
        whole=(f,None),joint=(f,q['forward']),
        split=(flow.patch(obs.now,pa,'forward'),flow.patch(obs.old,pb,'forward')),
        reverse=(flow.patch(obs.now,whole,'reverse'),q['reverse']),
        unsigned=(flow.patch(obs.now,whole,'unsigned'),q['unsigned']),
        short_b=(reference,q['forward']),short_b_reverse=(reference,q['reverse']),
        short_b_unsigned=(reference,q['unsigned']))
    if tuple(patches)!=MODES[1:]:
        raise ValueError('Control order')
    def amounts(vol,p):
        if p is None:
            return 0.,0.
        lookup,values,meta = p
        ids = (lookup[:-1]>=0).nonzero().flatten()
        net = .5*(values[...,4]-vol.view(-1,16,18)[ids,...,4]).abs().sum().item()
        return meta['debit'],net
    records = {}
    for name,(qa,qb) in patches.items():
        ma,na = amounts(obs.now,qa)
        mb,nb = amounts(obs.old,qb)
        records[name] = ma,mb,na,nb
    for family in (('joint','reverse','unsigned'),('short_b','short_b_reverse','short_b_unsigned')):
        vals = np.array([records[name][:2] for name in family])
        if not np.allclose(vals,vals[0],rtol=1.e-5,atol=1.e-5):
            raise ValueError('Mismatched forward and reverse controls')
    if not np.isclose(records['whole'][0],sum(records['split'][:2]),rtol=1.e-5,atol=1.e-5):
        raise ValueError('Changed A+B budget')
    cost = (a.groups,int(obs.proposal.permit.sum()),int((b.group>=0).sum()),
            core.conflicts,whole.conflicts,old.conflicts,core.iterations,whole.iterations,old.iterations)
    return patches,cost,tuple(v for record in records.values() for v in record)


def query(obs,head,table,k,selected,patches):
    """Sparse lookup at any requested addresses, with frozen C and D."""
    old,current = (x.reshape(-1,18) for x in (obs.old,obs.now))
    i,j = table[selected//16,:2].T.long()
    z = selected%16
    a = current[i.clamp_min(0)*16+z]*(i>=0)[:,None]
    b = old[j.clamp_min(0)*16+z]*(j>=0)[:,None]
    c,d = current[selected],old[selected]
    original = tp.fixed(a,b,c,d,head,k)
    scores = [original]
    def read(ids,patch):
        return patch[0][ids] if patch is not None else torch.full_like(ids,-1)
    for qa,qb in patches.values():
        x,y = read(i,qa),read(j,qb)
        live = ((x>=0)|(y>=0)).nonzero().flatten()
        out = original.clone()
        if len(live):
            u,v = a[live],b[live]
            for slot,data,sparse in ((x,u,qa),(y,v,qb)):
                if sparse is not None:
                    received = slot[live]
                    ok = received>=0
                    data[ok] = sparse[1][received[ok],z[live[ok]]]
            out[live] = tp.fixed(u,v,c[live],d[live],head,k)
        scores.append(out)
    return torch.stack(scores)


def assess(scope,obs,head,k,views,ms,ref,hist,records,performance):
    tic = monotonic()
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    patches,cost,account = plans(obs,views,k)
    planned = 1000*(monotonic()-tic)
    truth,selected,areas = fit.targets(scope,obs.i,k)
    start = monotonic()
    pred = torch.cat([query(obs,head,table,k,q,patches) for q in selected.split(16384)],1).numpy()
    elapsed = 1000*(monotonic()-start)
    key = (obs.scene,obs.i,k)
    for name,cm in zip(MODES,tp.confusion(truth,pred)):
        if name in ('still','short') and not np.array_equal(cm,ref[0].pop((obs.i,k,name))):
            raise ValueError('Original frame output changed')
        hist.append((*key,name,*cm.ravel()))
    for token,c,status,pos,neg in areas:
        hit,stale = (pred[:,pos]==c).sum(1),(pred[:,neg]!=17).sum(1)
        ident = (*key,token,c,status,0 if len(neg) else len(pos),len(pos) if len(neg) else 0,len(neg))
        r = ref[1].pop((obs.i,k,token))
        if (any(str(v)!=r[key] for key,v in zip(TRACK,ident)) or
            any(int(r[name+'_hit'])!=hit[j] or int(r[name+'_stale'])!=stale[j]
                for j,name in enumerate(('still','short_forward')))):
            raise ValueError('Original trajectory identity changed')
        records.append((*ident,*np.column_stack([hit,stale]).ravel()))
    performance.append((*key,*cost,ms,planned,elapsed,*account))


@torch.no_grad()
def run(d,root,fold,seed):
    out = root/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    model,head,training,held,anchors,inputs = fit.restore(d,seed,fold)
    scope = fit.with_targets(d,held)
    source = Path('experiment_reports/v174/full')/f'{fold}_{seed}'
    ref = outer.reference(source)
    for p in (Path(__file__),Path(flow.__file__),Path(outer.__file__),Path(diag.__file__),
              Path(fit.audit.__file__),source/'counts.csv.gz',source/'tracks.csv.gz'):
        inputs[str(p)] = stats.digest(p)
    seen,hist,records,performance = [],[],[],[]
    for obs in fit.stream(d,model,held):
        if obs.i in anchors or obs.scene not in held:
            raise ValueError('Training scene seen during outer evaluation')
        seen.append(obs.i)
        start = monotonic()
        pose = m.fp.tr.fc.planar(d.pack['prev2cur'][obs.i].numpy())
        dt = d.times[obs.i]-d.times[obs.i-1]
        views = flow.matched(obs.now,obs.old,obs.proposal,pose,dt)
        linked = (monotonic()-start)*1000
        for k in (1,2):
            assess(scope,obs,head,k,views,linked,ref,hist,records,performance)
    if (ref[0] or ref[1] or seen!=[d.ids[j] for j in sorted(d.anchors)
                                  if d.pack['scenes'][d.ids[j]] in held]):
        raise ValueError('Incomplete original controls')
    out.mkdir(parents=True)
    key = ('scene','anchor','step')
    stats.write(out/'counts.csv.gz',(*key,'method',*stats.CM),hist)
    stats.write(out/'tracks.csv.gz',(*TRACK,*(a+'_'+b for a in MODES for b in ('hit','stale'))),records)
    stats.write(out/'timing.csv',(*key,*COST,*(a+'_'+b for a in MODES[1:] for b in ACCOUNT)),performance)
    meta = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
            seed=seed,fold=fold,training=training,held=held,anchors=seen,original_confusions=4*len(seen),
            original_tracks=len(records),seconds=monotonic()-tic,threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('tested',fold,seed,len(seen),len(records),round(meta['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202/held'))
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    d = fit.inputs()
    for seed in opt.seeds:
        for fold in opt.folds:
            run(d,opt.root,fold,seed)
