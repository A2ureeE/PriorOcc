"""Randomly reassign grid motion between similarly sized predicted cars.

A camera-only assignment is frozen before looking at evaluation tracks.
Correct and exchanged signs share the same per-voxel debit. Unmatched
components remain still in both arms. These are diagnostic outputs only.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v182 as ev

fit,m,stats,transfer = ev.fit,ev.m,ev.stats,ev.transfer
ARMS = ('short','value','protect')
DRAWS = (18200,18201,18202)
SIGNS = ('own','other')
METHODS = ('still',*(a+'_'+b for a in ARMS for b in SIGNS))
SUPPORT = ('eligible','matched','positive','natural_mass','common_mass',
           'unique_receivers','distinct_cars','same_car','unresolved','distinct_mass')


def assignment(size,columns,step,eligible,rng):
    """Maximum eligible coverage, then random tie breaking; unmatched rows stay put."""
    ids = np.flatnonzero(eligible)
    donor = np.arange(len(size))
    if len(ids)<2:
        return donor
    # A permutation retains the population of vectors per frame. Every
    # accepted cycle has at least two components moving to distinct cells.
    def close(x):
        y = np.asarray(x)[ids]
        if not np.isfinite(y).all() or np.any(y<=0):
            raise ValueError('Invalid component size')
        return np.maximum(y[:,None],y[None])<=2.*np.minimum(y[:,None],y[None])
    motion = np.asarray(step)[ids]
    ok = close(size) & close(columns) & np.any(motion[:,None]!=motion[None],axis=2)
    n = len(ids)
    # The total random tie cost is strictly less than one dropped proposal.
    cost = np.where(ok,rng.random((n,n))/(n+1),n+2.)
    np.fill_diagonal(cost,1.)
    rows,cols = linear_sum_assignment(cost)
    if not np.all(ok[rows,cols] | (rows==cols)):
        raise ValueError('Invalid permutation')
    donor[ids[rows]] = ids[cols]
    return donor


@dataclass
class Match:
    ids: np.ndarray
    active: np.ndarray
    mass: np.ndarray
    natural: float


def intervention(obs,plan,gate,rng):
    p,k = obs.proposal,plan.k
    counts = np.bincount(p.group,minlength=plan.groups)
    natural = np.bincount(p.group,weights=plan.amount.sum(1).numpy(),minlength=plan.groups)
    active = gate & (natural>0)
    velocity = torch.as_tensor(p.velocity,dtype=torch.float32)
    step = torch.round(velocity*(.5*k/m.probe.STEP)).numpy()
    idx = assignment(np.expm1(p.features[:,0]),counts,step,active,rng)
    selected = idx!=np.arange(len(idx))
    if np.any(selected & ~active) or len(np.unique(idx))!=len(idx):
        raise ValueError('Invalid donor or repeated motion')
    wrong = p._replace(velocity=p.velocity[idx])
    substitute = transfer.plan(obs.now,wrong,k)
    shared = torch.minimum(plan.share,substitute.share)
    x,y = plan.xy.T
    amount = shared*obs.now[x,y,:,4]
    mass = np.bincount(p.group,weights=amount.sum(1).numpy(),minlength=plan.groups)*selected
    results = {}
    for arm,packet in zip(SIGNS,(plan,substitute)):
        bounded = packet._replace(share=shared,amount=amount)
        q = transfer.patch(obs.now,bounded,selected,'forward')
        if not np.isclose(q[2]['debit'],mass.sum(),rtol=1.e-5,atol=1.e-5):
            raise ValueError('Unequal movement')
        results[arm] = q
    return results,Match(idx,active,mass,float(natural[active].sum()))


def true_cars(d,obs):
    """Scoring only. If multiple visible annotated cars overlap, mark ambiguous."""
    part = obs.proposal
    tag = [set() for _ in range(len(part.permit))]
    flat = np.full(40000,-1,np.int64)
    flat[part.xy[:,0]*200+part.xy[:,1]] = part.group
    i = obs.i
    for t,(voxels,_) in d.strata.tracks(i).items():
        if d.strata.box[i][t]['class_id']!=4:
            continue
        for j in np.unique(flat[voxels//16]):
            if j>=0:
                tag[j].add(t)
    return np.array([next(iter(a)) if len(a)==1 else '' for a in tag],object)


def reliability(match,tags):
    chosen = match.ids!=np.arange(len(tags))
    live = match.mass>0.
    receiver = live & (tags!='')
    known = receiver & (tags[match.ids]!='')
    same = known & (tags==tags[match.ids])
    distinct = known & ~same
    return (int(match.active.sum()),int(chosen.sum()),int(live.sum()),match.natural,float(match.mass.sum()),
            int(receiver.sum()),int(distinct.sum()),int(same.sum()),int((live & ~known).sum()),
            float(match.mass[distinct].sum()))


def controls(obs,k,plan,gates,seed,draw):
    rng = np.random.default_rng([draw,seed,obs.i,k])
    result,pairs = {},{}
    # The exact same gate schedule receives the same random assignment.
    state = rng.bit_generator.state
    for arm in ARMS:
        rng.bit_generator.state = state
        updates,pairs[arm] = intervention(obs,plan,gates[arm][:,k-1],rng)
        for key in SIGNS:
            result[arm+'_'+key] = updates[key]
    return result,pairs


def score(d,obs,k,head,gates,ref,seed,frames,tracks,support):
    i = obs.i
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    plan = transfer.plan(obs.now,obs.proposal,k)
    for draw in DRAWS:
        patches,pairs = controls(obs,k,plan,gates,seed,draw)
        # Neither continuous motion nor donor selection sees the labels.
        truth,keep,regions = fit.targets(d,i,k)
        names = true_cars(d,obs)
        scores = fit.predict(obs,table,keep,head,k,patches)
        hist = m.tp.confusion(truth,scores)
        if not np.array_equal(hist[0],ref[i,k]):
            raise ValueError('Baseline drift')
        for method,cm in zip(METHODS,hist):
            frames.append((draw,obs.scene,i,k,method,*cm.ravel()))
        for arm,case in pairs.items():
            support.append((draw,obs.scene,i,k,arm,*reliability(case,names)))
        for token,c,status,a,b in regions:
            moving = len(b)>0
            row = (obs.scene,i,k,token,c,status,0 if moving else len(a),len(a) if moving else 0,len(b))
            rates = np.stack([(scores[:,a]==c).sum(1),(scores[:,b]!=17).sum(1)],1)
            tracks.append((draw,*row,*rates.ravel()))
    del ref[i,k]


@torch.no_grad()
def run(d,root,fitroot,seed,fold):
    out = root/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    model,head,training,held,anchors,inputs = fit.restore(d,seed,fold)
    folder = fitroot/'fit'/f'{fold}_{seed}'
    heads = ev.heads(d,folder,fold,seed,training,held,anchors,inputs)
    archive = fitroot/'held'/f'{fold}_{seed}'
    records = archive/'counts.csv.gz'
    if stats.digest(records)!=json.loads((archive/'run.json').read_text())['outputs'][records.name]:
        raise ValueError('Unverified reference')
    baseline = {(int(r['anchor']),int(r['step'])):np.array([int(r[f]) for f in stats.CM]).reshape(18,18)
                for r in stats.read(records) if r['method']=='still'}
    for p in (Path(__file__),Path(ev.__file__),folder/'gates.json',archive/'run.json',records,archive/'tracks.csv.gz'):
        inputs[str(p)] = stats.digest(p)
    d = fit.with_targets(d,held)
    frames,tracks,eligibility = [],[],[]
    for obs in fit.stream(d,model,held):
        gates = ev.activation(obs.proposal,heads)
        for k in (1,2):
            score(d,obs,k,head,gates,baseline,seed,frames,tracks,eligibility)
    if baseline:
        raise ValueError('Missing frame')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',('draw','scene','anchor','step','method',*stats.CM),frames)
    stats.write(out/'tracks.csv.gz',('draw',*ev.TRACK,
                *(m+'_'+f for m in METHODS for f in ('hit','stale'))),tracks)
    stats.write(out/'support.csv.gz',('draw','scene','anchor','step','method',*SUPPORT),eligibility)
    meta = dict(seed=seed,fold=fold,held=held,inputs=inputs,draws=DRAWS,
                outputs={f.name:stats.digest(f) for f in sorted(out.iterdir())},
                threads=torch.get_num_threads(),seconds=time.monotonic()-start)
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('swap',seed,fold,len(frames),round(meta['seconds'],2),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v182'))
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v182/swap'))
    cli.add_argument('--seeds',type=int,nargs='+',default=(0,1),choices=(0,1))
    cli.add_argument('--folds',nargs='+',default=list(m.FOLDS),choices=list(m.FOLDS))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    data = fit.inputs()
    for seed in args.seeds:
        for fold in args.folds:
            run(data,args.out,args.root,seed,fold)
