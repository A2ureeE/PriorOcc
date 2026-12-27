"""Dissect false occupied predictions at actually vacated car sites.

Each causal prediction uses the original fold's student and short action.
Truth selects the diagnostics afterwards. Clearing a class from a route
is explicitly privileged analysis, never a deployable score.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v182 as outer
from tools.eval import audit_path_motion as geo
from tools.eval import record_v198 as recorder

fit,m,stats = outer.fit,outer.m,outer.stats
tp = m.tp
BASE = ('scene','anchor','step','track','paired','sites','still_stale','short_stale',
        'newly_cleared','newly_blocked')
DETAIL = ('old_car','other_class','old_ground','raw_car_at_actual','raw_car_at_warped','same_actual_site',
          'same_actual_pillar','has_candidate','has_match','has_debit','has_arrival','both',
          'a_full_free','b_full_free','c_full_free','d_full_free',
          'ab_free','ac_free','ad_free','acd_free','abc_free','abd_free','bcd_free','all_free',
          'abc_without_d','ab_only','a_only','world_no_car','ego_no_car',
          'moved_a_car','raw_b_car','raw_c_car','raw_d_car')
# These two partitions are independent. The first says why no full
# transfer occurred. The second asks which evidence would have to change.
STAGES = ('route_outside','different_pillar','different_height','missed_source','not_matched',
          'no_capacity','simultaneous_arrival','partial_debit','full_debit')
CAUSES = ('a_sufficient','b_needed','local_needed','b_or_local','b_and_local','non_car')
COUNTS = (*DETAIL,*STAGES,*CAUSES)


def release(x):
    y = x.clone()
    y[:,17] += y[:,4]
    y[:,4] = 0.
    return y


def interventions(head,k,inputs):
    a,b,c,d = inputs
    released = tuple(release(x) for x in inputs)
    blank = torch.zeros_like(a)
    def free(tags):
        values = [y if t in tags else x for t,x,y in zip('abcd',inputs,released)]
        return (tp.fixed(*values,head,k)==17).numpy()
    def remove(tags):
        values = [blank if t in tags else x for t,x in zip('abcd',inputs)]
        return (tp.fixed(*values,head,k)==17).numpy()
    masks = [free(t) for t in ('a','b','c','d','ab','ac','ad','acd','abc','abd','bcd','abcd')]
    # Class-to-air interventions retain every competing class. Whole-route
    # removals below are only to detect non-vehicle obstruction.
    direct = [remove(t) for t in ('d','cd','bcd')]
    seen = [(x.argmax(1)==4).numpy() for x in inputs]
    absent = [~(seen[0]|seen[1]),~(seen[2]|seen[3])]
    top = seen
    a_free,ab,acd,total = masks[0],masks[4],masks[7],masks[-1]
    if ((a_free&~total).any() or (ab&~total).any() or (acd&~total).any()):
        raise ValueError('Class removal must not turn a vacancy into occupancy')
    pending = ~a_free&total
    causes = [a_free,pending&ab&~acd,pending&~ab&acd,pending&ab&acd,pending&~ab&~acd,~total]
    if not (np.stack(causes).sum(0)==1).all():
        raise ValueError('Unassigned route cause')
    return (*masks,*direct,*absent,*top),causes


def actual_sites(obs,e,t,token,ids,projected):
    """Match each vacancy to every admissible original GT voxel."""
    raw,points = e.tracks(obs.i)[token]
    xyz = geo.grid_index(points,e.pose[t])
    ok = ((xyz>=0)&(xyz<np.array([200,200,16]))).all(1)&~geo.inside(points,e.box[t][token])
    q = np.ravel_multi_index(xyz[ok].T,(200,200,16))
    good = np.isin(q,ids)
    v = raw[ok][good]
    j = np.searchsorted(ids,q[good])
    if not np.array_equal(np.unique(j),np.arange(len(ids))):
        raise ValueError('No original car at observed vacancy')
    matches = [(obs.now.reshape(-1,18)[v].argmax(1)==4).numpy(),v==projected[j],
               v//16==projected[j]//16]
    return tuple(np.bincount(j,weights=x,minlength=len(ids))>0 for x in matches)


def path_inputs(obs,table,sites,patch):
    """Normalized A B C D from the frozen fixed_flux path reader."""
    old,now = (q.reshape(-1,18) for q in (obs.old,obs.now))
    x = torch.as_tensor(sites,dtype=torch.long)
    z = x%16
    a,b = table[x//16,:2].T.long()
    def at(source,ids):
        return source[ids.clamp_min(0)*16+z]*(ids>=0)[:,None]
    initial = at(now,a)
    revised = initial.clone()
    lookup,values,_ = patch
    idx = lookup[a]
    ok = idx>=0
    revised[ok] = values[idx[ok],z[ok]]
    return a,z,initial,(revised,at(old,b),now[x],old[x])


def departure(obs,plan,patch,debit,arrival,lookup,a,z,prior,same_site,same_col):
    q = lookup[a]
    chosen = q>=0
    admitted = torch.zeros_like(chosen)
    if chosen.any():
        permit = torch.from_numpy(obs.proposal.permit)
        admitted[chosen] = permit[plan.group[q[chosen]]]
    touched = patch[0][a]
    sent,received = torch.zeros(len(a)),torch.zeros(len(a))
    ok = touched>=0
    sent[ok],received[ok] = debit[touched[ok],z[ok]],arrival[touched[ok],z[ok]]
    x = [chosen.numpy(),admitted.numpy(),(sent>0).numpy(),(received>0).numpy(),
         ((sent>0)&(received>0)).numpy()]
    raw = (prior.argmax(1)==4).numpy()
    spent = ((prior[:,4]-sent).abs()<=1.e-6).numpy()
    valid = (a>=0).numpy()
    source = valid&same_col&same_site&raw
    stages = [~valid,valid&~same_col,valid&same_col&~same_site,valid&same_site&~raw,
              source&~x[1],source&x[1]&~x[2],source&x[2]&x[3],
              source&x[2]&~x[3]&~spent,source&x[2]&~x[3]&spent]
    if not (np.stack(stages).sum(0)==1).all():
        raise ValueError('Unassigned transfer stage')
    return x,stages


def diagnostics(obs,e,k,head,table,token,sites,truth,source,pred,ledger):
    plan,patch,debit,arrival,lookup = ledger
    i = obs.i
    pos = np.searchsorted(source,sites)
    if not np.array_equal(source[pos],sites) or not np.all(truth[pos]==17):
        raise ValueError('Unobserved vacancy')
    before,after = pred[:,pos]
    stale = after!=17
    base = (obs.scene,i,k,token,len(sites),(before!=17).sum(),stale.sum(),
           ((before!=17)&~stale).sum(),((before==17)&stale).sum())
    if not stale.any():
        return base,(0,)*len(COUNTS)
    old = after[stale]
    ids = sites[stale]
    a,z,initial,args = path_inputs(obs,table,ids,patch)
    if (not np.array_equal(tp.fixed(*args,head,k).numpy(),old) or
        not np.array_equal(tp.fixed(initial,*args[1:],head,k).numpy(),before[stale])):
        raise ValueError('Different mixed path label')
    projected = (a*16+z).numpy()
    raw,site,col = actual_sites(obs,e,i+k,token,ids,projected)
    warped = (initial.argmax(1)==4).numpy()
    extras,stages = departure(obs,plan,patch,debit,arrival,lookup,a,z,initial,site,col)
    routes,causes = interventions(head,k,args)
    values = [old==4,old!=4,(old>=11)&(old<=14),raw,warped,site,col,*extras,*routes,*stages,*causes]
    if len(values)!=len(COUNTS):
        raise ValueError('Incomplete mechanism table')
    return base,tuple(int(x.sum()) for x in values)


def groups(e,i,t):
    linked = {g.track:g.vacated for g in fit.audit.reach.labels.groups(e,i,t) if g.cls==4}
    pending = {}
    for token,c,status,kind,ids in e.subsets(i,t):
        if c==4 and status=='moving' and kind=='vacated':
            pending[token] = ids
    for token,ids in pending.items():
        if token in linked and not np.isin(linked[token],ids).all():
            raise ValueError('Invalid paired support')
        yield token,False,ids
        if token in linked:
            yield token,True,linked[token]


def score_frame(obs,d,head,k,ref,events):
    plan = fit.transfer.plan(obs.now,obs.proposal,k)
    patch = fit.transfer.patch(obs.now,plan,obs.proposal.permit,'forward')
    debit,arrival = recorder.ledger(obs.now,plan.xy,plan.velocity.numpy(),patch,k)
    lookup = torch.full((40001,),-1,dtype=torch.long)
    lookup[plan.xy[:,0]*200+plan.xy[:,1]] = torch.arange(len(plan.xy))
    flow = (plan,patch,debit,arrival,lookup)
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    truth,selected,regions = fit.targets(d,obs.i,k)
    preds = fit.predict(obs,table,selected,head,k,{'short':patch})
    cms = m.tp.confusion(truth,preds)
    for name,cm in zip(('still','short'),cms):
        if not np.array_equal(cm,ref[0].pop((obs.i,k,name))):
            raise ValueError('Changed original confusion')
    for token,c,status,a,b in regions:
        row = ref[1].pop((obs.i,k,token))
        for j,name in enumerate(('still','short_forward')):
            if (int(row[name+'_hit'])!=(preds[j,a]==c).sum()
                or int(row[name+'_stale'])!=(preds[j,b]!=17).sum()):
                raise ValueError('Unmatched original track')
    memo = {}
    for token,linked,sites in groups(d.strata,obs.i,obs.i+k):
        if token not in memo or not np.array_equal(memo[token][0],sites):
            identity,counts = diagnostics(obs,d.strata,k,head,table,token,sites,
                                         truth,selected.numpy(),preds,flow)
            memo[token] = sites,identity,counts
        _,identity,counts = memo[token]
        events.append((*identity[:4],int(linked),*identity[4:],*counts))
    return len(regions)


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
    for p in (Path(__file__),Path(outer.__file__),Path(geo.__file__),Path(recorder.__file__),
              Path(fit.audit.__file__),source/'counts.csv.gz',source/'tracks.csv.gz'):
        inputs[str(p)] = stats.digest(p)
    seen,rows = [],[]
    checks = 0
    for obs in fit.stream(d,model,held):
        if obs.i in anchors or obs.scene not in held:
            raise ValueError('Training scene seen during outer evaluation')
        seen.append(obs.i)
        for k in (1,2):
            checks += score_frame(obs,scope,head,k,ref,rows)
    if (ref[0] or ref[1] or seen!=[d.ids[j] for j in sorted(d.anchors)
                                  if d.pack['scenes'][d.ids[j]] in held]):
        raise ValueError('Incomplete original controls')
    out.mkdir(parents=True)
    p = out/'residues.csv.gz'
    stats.write(p,(*BASE,*COUNTS),rows)
    meta = dict(inputs=inputs,outputs={p.name:stats.digest(p)},seed=seed,fold=fold,training=training,
            held=held,anchors=seen,original_confusions=4*len(seen),original_tracks=checks,
            rows=len(rows),seconds=monotonic()-tic,threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('diagnosed',fold,seed,len(seen),checks,len(rows),round(meta['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202/diagnostic'))
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    d = fit.inputs()
    for seed in opt.seeds:
        for fold in opt.folds:
            run(d,opt.root,fold,seed)
