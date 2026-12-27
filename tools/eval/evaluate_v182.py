"""Evaluate gated short-range vehicle transfer on strict spatial holdouts."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v182 as fit

prop,stats,transfer,m = fit.prop,fit.stats,fit.transfer,fit.m
MODES = ('still',*prop.ARMS,'reverse_value','reverse_protect')
TRACK = fit.audit.INFO
FIELDS = ('hit','stale','motion_m','combined_m','moved','velocity_error_mps','closer','farther')
METRICS = ('moving','available','mass')


def heads(d,folder,fold,seed,training,held,anchors,hashes):
    meta = json.loads((folder/'gates.json').read_text())
    if (meta['fit']!=training or meta['held']!=held or meta['seed']!=seed or meta['fold']!=fold
        or meta['inputs']!=hashes or meta['anchors']!=anchors or set(training)&set(held)
        or any(stats.digest(folder/p)!=h for p,h in meta['outputs'].items())):
        raise ValueError('Unverified fit provenance')
    for r in stats.read(folder/'frames.csv'):
        if (r['scene'] not in training or int(r['anchor']) not in anchors
           or d.pack['scenes'][int(r['anchor'])]!=r['scene']):
            raise ValueError('Test scene leakage')
    return {name:[prop.Linear.from_data(g['models'][name]) for g in meta['gates']]
            for name in ('value','protect')}


def activation(p,models):
    return {key:prop.acceptance(p,key,models.get(key)) for key in prop.ARMS}


def admission(obs,k,gates):
    """Fix every intervention and speed before reading scoring annotations."""
    p = obs.proposal
    packet = transfer.plan(obs.now,p,k)
    possible = packet.amount.sum(1).numpy()>0
    # Keep the actual float32, nearest-cell displacement used by shifted().
    # Re-rounding float64 velocities can change a cell at a half-grid tie.
    displacement = torch.round(packet.velocity*(.5*k/m.probe.STEP)).numpy()*m.probe.STEP
    patches,applied,counts = {},{},[]
    applied['still'] = np.zeros_like(p.velocity[p.group])
    for mode in MODES[1:]:
        name = mode.removeprefix('reverse_')
        backwards = mode!=name
        gate = gates[name][:,k-1]
        patch = transfer.patch(obs.now,packet,gate,'reverse' if backwards else 'forward')
        patches[mode] = patch
        move = possible & gate[p.group]
        accepted = np.unique(p.group[move])
        applied[mode] = np.where(move[:,None],-displacement if backwards else displacement,0.)
        counts.extend((len(accepted),int(move.sum()),patch[2]['debit']))
        if backwards and not np.isclose(patches[name][2]['debit'],patch[2]['debit']):
            raise ValueError('Unmatched directional control')
    return patches,applied,counts


def velocity_scores(d,obs,k,token,lookup,delta):
    """Current visible GT pillars are a scoring population only."""
    e = d.strata
    i,t = obs.i,obs.i+k
    columns = np.unique(e.tracks(i)[token][0]//16)
    current = m.probe.old.support.local(e.box[i][token]['translation'],e.pose[i])[:2]
    goal = m.probe.old.support.local(e.box[t][token]['translation'],e.pose[t])[:2]
    actual = m.displacement(e,i,token,i,t)
    forecast = obs.motion.forecast[k]
    v = delta[lookup[columns]]
    aligned = (current+v)@forecast[:2,:2].T+forecast[:2,2]
    distance = np.linalg.norm(actual)
    error = np.linalg.norm(v-actual,axis=2)
    motion = error.mean(0)
    combined = np.linalg.norm(aligned-goal,axis=2).mean(0)
    moved = np.any(v!=0.,axis=2).mean(0)
    # Actual timing only enters scoring, never the predicted displacement.
    dt = d.times[t]-d.times[i]
    if not .1*k<dt<k:
        raise ValueError('Nonconsecutive velocity target')
    velocity = np.linalg.norm(v/(.5*k)-actual/dt,axis=2).mean(0)
    better = (error<distance-1.e-8).mean(0)
    worse = (error>distance+1.e-8).mean(0)
    return np.stack([motion,combined,moved,velocity,better,worse],axis=1),distance,len(columns)


def reference(root):
    cm = {}
    for r in stats.read(root/'counts.csv.gz'):
        if r['method'] not in ('still','short_forward'):
            continue
        key = int(r['anchor']),int(r['step']),'still' if r['method']=='still' else 'short'
        if key in cm:
            raise ValueError('Duplicate v174 reference')
        cm[key] = np.array([int(r[q]) for q in stats.CM]).reshape(18,18)
    tracks = {}
    for r in stats.read(root/'tracks.csv.gz'):
        key = int(r['anchor']),int(r['step']),r['track']
        if key in tracks:
            raise ValueError('Duplicate v174 track')
        tracks[key] = r
    return cm,tracks


def score(d,obs,k,head,gates,ref,records,boxes,frames):
    i,p = obs.i,obs.proposal
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    start = time.monotonic()
    patches,applied,counts = admission(obs,k,gates)
    elapsed = time.monotonic()-start
    truth,keep,regions = fit.targets(d,i,k)
    scores = fit.predict(obs,table,keep,head,k,patches)
    hist = m.tp.confusion(truth,scores)
    for name,cm in zip(MODES,hist):
        if name in ('still','short') and not np.array_equal(cm,ref[0].pop((i,k,name))):
            raise ValueError('Original v174 confusion changed')
        records.append((obs.scene,i,k,name,*cm.ravel()))
    lookup = np.full(40000,-1,np.int64)
    lookup[p.xy[:,0]*200+p.xy[:,1]] = np.arange(len(p.xy))
    v = np.stack([applied[name] for name in MODES],axis=1)
    # Index -1 means that the frozen student did not select a car there.
    v = np.concatenate([v,np.zeros((1,len(MODES),2))])
    for token,c,status,a,b in regions:
        hit = (scores[:,a]==c).sum(1)
        stale = (scores[:,b]!=17).sum(1)
        source = ref[1].pop((i,k,token))
        moving = len(b)>0
        identity = (obs.scene,i,k,token,c,status,0 if moving else len(a),len(a) if moving else 0,len(b))
        if any(str(x)!=source[field] for field,x in zip(TRACK,identity)):
            raise ValueError('Unmatched v174 region')
        for j,method in enumerate(('still','short_forward')):
            if int(source[method+'_hit'])!=hit[j] or int(source[method+'_stale'])!=stale[j]:
                raise ValueError('Unmatched v174 region counts')
        errors,travel,n = velocity_scores(d,obs,k,token,lookup,v)
        ego = m.ego_group(d.pack['prev2cur'][i].numpy())
        boxes.append((*identity,travel,n,ego,travel/(d.times[i+k]-d.times[i]),
                      *np.column_stack([hit,stale,errors]).ravel()))
    frames.append((obs.scene,i,k,*obs.duration,elapsed*1000,len(p.permit),int(p.permit.sum()),*counts))


@torch.no_grad()
def run(d,root,trained,seed,fold):
    out = root/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    model,head,training,held,anchors,hashes = fit.restore(d,seed,fold)
    folder = trained/f'{fold}_{seed}'
    models = heads(d,folder,fold,seed,training,held,anchors,hashes)
    d = fit.with_targets(d,held)
    source = Path('experiment_reports/v174/full')/f'{fold}_{seed}'
    ref = reference(source)
    inputs = dict(hashes)
    for p in (folder/'gates.json',Path(__file__),source/'counts.csv.gz',source/'tracks.csv.gz'):
        inputs[str(p)] = stats.digest(p)
    records,boxes,frames,seen = [],[],[],[]
    for j,obs in enumerate(fit.stream(d,model,held)):
        if obs.scene not in held or obs.i in anchors:
            raise ValueError('Split overlap')
        seen.append(obs.i)
        gates = activation(obs.proposal,models)
        for k in (1,2):
            score(d,obs,k,head,gates,ref,records,boxes,frames)
    if ref[0] or ref[1] or seen!=[d.ids[j] for j in sorted(d.anchors) if d.pack['scenes'][d.ids[j]] in held]:
        raise ValueError('Incomplete held-out comparison')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',('scene','anchor','step','method',*stats.CM),records)
    stats.write(out/'tracks.csv.gz',(*TRACK,'motion_truth_m','source_pillars','ego','true_mps',
                *(m+'_'+v for m in MODES for v in FIELDS)),boxes)
    stats.write(out/'timing.csv',('scene','anchor','step','prepare_ms','propose_ms',
                'state_bytes','all_patches_ms','components','passed',
                *(m+'_'+v for m in MODES[1:] for v in METRICS)),frames)
    manifest = dict(fold=fold,seed=seed,inputs=inputs,outputs={q.name:stats.digest(q) for q in sorted(out.iterdir())},
           matched_frames=len(frames),matched_tracks=len(boxes),held=held,anchors=seen,
           threads=torch.get_num_threads(),seconds=time.monotonic()-start)
    (out/'run.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('held',seed,fold,len(seen),len(boxes),round(manifest['seconds'],2),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v182/held'))
    cli.add_argument('--fit',type=Path,default=Path('experiment_reports/v182/fit'))
    cli.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=[0,1])
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    data = fit.inputs()
    for seed in args.seeds:
        for fold in args.folds:
            run(data,args.out,args.fit,seed,fold)
