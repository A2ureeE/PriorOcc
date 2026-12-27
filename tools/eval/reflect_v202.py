"""Replay the selected v202 time policy on the two frozen v150 RGB students."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v202 as outer
from tools.eval import record_v190 as replay
from tools.eval import audit_path_motion as geo

flow,fit,stats = outer.flow,outer.fit,outer.stats
prior,base,ar = replay.prior,replay.base,replay.ar
ARMS = ('still','short','core','whole','joint','split','chosen','reverse','unsigned')
MODIFIED = ARMS[1:]
METRICS = tuple(f'{q}_{name}_{field}' for q in stats.REGIONS for name in ARMS
                for field in ('hit','occupied'))
COST = ('selected_groups','matched','ledger_A','ledger_B','link_ms','plan_ms','reference_mass',
        'moved_current','moved_history','reverse_current','reverse_history','split_current','split_history')


def build(now,old,views,k,short):
    a,b = views
    first = monotonic()
    current = flow.plan(now,a,k,True)
    history = flow.plan(old,b,k,True)
    whole = flow.patch(now,current,'forward')
    previous = flow.patch(old,history,'forward') if k==1 else None
    elapsed = (monotonic()-first)*1000
    f,g = flow.balance(current,history)
    def both(method):
        return flow.patch(now,current,method),flow.patch(old,history,method) if k==1 else None
    patches = dict(short=(short,None),core=(flow.patch(now,flow.plan(now,a,k,False),'forward'),None),
        whole=(whole,None),joint=(whole,previous if k==1 else flow.patch(old,history,'forward')),
        split=(flow.patch(now,f,'forward'),flow.patch(old,g,'forward')),
        chosen=(whole,previous),reverse=both('reverse'),unsigned=both('unsigned'))
    if tuple(patches)!=MODIFIED:
        raise ValueError('Unexpected deployment candidates')
    def mass(name):
        return [0. if q is None else q[2]['debit'] for q in patches[name]]
    if (not np.allclose([mass('reverse'),mass('unsigned')],mass('chosen'),rtol=1.e-5,atol=1.e-5)
        or not np.isclose(sum(mass('split')),sum(mass('whole')),rtol=1.e-5,atol=1.e-5)):
        raise ValueError('Directional or matched-budget failure')
    return patches,(elapsed,short[2]['debit'],*mass('chosen'),*mass('reverse'),*mass('split'))


def freeze(previous,current,plans,row):
    old,now = (outer.tp.normalized(x[0]) for x in (previous,current))
    pose = ar.fp.tr.fc.planar(row['prev2cur'][-1].numpy())
    dt = float(row['gaps'][-1])
    proposal = fit.prop.propose(current[1:],previous[1:],pose,dt)
    start = monotonic()
    views = flow.matched(now,old,proposal,pose,dt)
    link = 1000*(monotonic()-start)
    actions,measurements = {},{}
    for k in (1,2):
        a,b = views
        actions[k],times = build(now,old,views,k,plans[k]['forward'])
        measurements[k] = (a.groups,int(proposal.permit.sum()),int((a.group>=0).sum()),
                            int((b.group>=0).sum()),link,*times)
    return actions,measurements


def readout(head,pair,table,valid,k,patches):
    """One anchor provides both world routes. The other paths remain frozen."""
    scores = defaultdict(list)
    for ix in torch.as_tensor(valid,dtype=torch.long).split(16384):
        x = ar.fp.query(pair,table,ix)
        ref = head.decide(x,k)
        scores['still'].append(ref.numpy())
        a,b = table[ix//16,:2].T.long()
        z = ix%16
        for name,(p,q) in patches.items():
            i = p[0][a]
            j = q[0][b] if q is not None else torch.full_like(i,-1)
            live = ((i>=0)|(j>=0)).nonzero().flatten()
            out = ref.clone()
            if len(live):
                votes = x[live].float()
                for slot,lookup,edit in ((0,i,p),(1,j,q)):
                    if edit is not None:
                        rows = lookup[live]
                        keep = rows>=0
                        votes[keep,slot] = edit[1][rows[keep],z[live[keep]]]
                out[live] = head.decide(votes,k)
            scores[name].append(out.numpy())
    result = {name:np.concatenate(v) for name,v in scores.items()}
    if not np.array_equal(result['chosen'],result['joint' if k==1 else 'whole']):
        raise ValueError('Frozen release policy disagrees with its component')
    return result


def track_rows(strata,i,k,valid,scores,reference):
    t = i+k
    groups = defaultdict(dict)
    for token,c,status,kind,ids in strata.subsets(i,t):
        ix = np.searchsorted(valid,ids)
        if not np.array_equal(valid[ix],ids):
            raise ValueError('Inconsistent visible positions')
        groups[token,c,status][kind] = ix
    for (token,c,status),regions in sorted(groups.items()):
        item = reference.pop((i,k,token))
        parked = prior.replay.stationary(strata.box[i].get(token),strata.box[t][token],token in strata.tracks(i))
        if (int(item['cls'])!=c or item['status']!=status or int(item['static'])!=int(parked)
                or int(item['target_frame'])!=t):
            raise ValueError('Different original track')
        values = []
        for tag in stats.REGIONS:
            cols = regions.get(tag,np.empty(0,np.int64))
            if len(cols)!=int(item[tag]):
                raise ValueError('Unmatched region')
            for name in ARMS:
                prediction = scores[name][cols]
                pair = (int((prediction==c).sum()),int((prediction!=17).sum()))
                if name in ('still','short'):
                    old = 'still' if name=='still' else 'forward'
                    if tuple(int(item[f'{tag}_{old}_{field}']) for field in ('hit','occupied'))!=pair:
                        raise ValueError('Reference vehicle prediction differs')
                values.extend(pair)
        yield (*(item[field] for field in prior.IDENTITY),*values)


@torch.inference_mode()
def run(root,source,seed):
    out = root/f'seed_{seed}'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    pack,groups,ids,files,entries = base.load_split()
    for shard in json.loads(base.MANIFEST.read_text())['shards']:
        if shard['phase']=='test' and base.digest(ar.ROOT/shard['name'])!=shard['sha256']:
            raise ValueError('Changed RGB archive')
    state,meta = prior.replay.checkpoint('reflect',seed)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    cm,_,references = replay.source_counts(source,seed,meta['sha256'])
    ref = {key:x for key,x in cm.items() if key[3] in (1,2)}
    path = source/f'seed_{seed}'/'tracks.csv.gz'
    if stats.digest(path)!=json.loads(references[0].read_text())['outputs'][path.name]:
        raise ValueError('Invalid trajectory reference')
    trajectories = {(int(r['anchor']),int(r['step']),r['track']):r for r in stats.read(path)
                    if int(r['step']) in (1,2)}
    strata = geo.Strata(pack,ids,{},{})
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,outer.__file__,flow.__file__,
        fit.prop.__file__,prior.__file__,prior.sparse.__file__,flow.shape.__file__,prior.full.__file__,
        outer.tp.__file__,prior.replay.__file__,base.__file__,ar.__file__,ar.core.__file__,ar.fp.__file__,
        geo.__file__,path,base.MANIFEST,*references)}
    inputs.update({str(f):stats.digest(f) for f in files.values()})
    records,tracks,clocks = [],[],[]
    for duo in groups:
        for seq in duo:
            scene = pack['scenes'][seq[0]]
            previous = None
            for j,i in enumerate(seq[:-4]):
                row = base.window(i,entries,files)
                active = len(base.targets(seq,j))>1
                current,odom,plans,_ = prior.infer(model,row,previous,j,active)
                if active:
                    actions,timing = freeze(previous,current,plans,row)
                    # Action formation sees no targets, labels or true poses.
                    pair = previous[0],current[0]
                    actual = base.load_targets(files,[i,i+1,i+2],strata.labels,strata.masks)
                    for k,(t,truth,mask) in enumerate(actual[1:],1):
                        table = ar.fp.indices(odom,k,200,200,'cpu')
                        valid = np.flatnonzero(mask&(truth<18))
                        scores = readout(model.head,pair,table,valid,k,actions[k])
                        matrix = outer.tp.confusion(truth[valid],np.stack([scores[a] for a in ARMS]))
                        for a,x in zip(ARMS,matrix):
                            if a in ('still','short'):
                                old = 'still' if a=='still' else 'forward'
                                if not np.array_equal(x,ref.pop((scene,i,t,k,old))):
                                    raise ValueError('Unmatched full-frame control')
                            records.append((scene,i,k,a,*x.ravel()))
                        tracks.extend(track_rows(strata,i,k,valid,scores,trajectories))
                        clocks.append((scene,i,k,*timing[k]))
                    del actions,pair,actual
                    strata.labels.pop(i)
                    strata.masks.pop(i)
                previous = current
                del row,plans
                if (j+1)%8==0:
                    base.release_memory()
                if (j+1)%12==0:
                    print('RGB',seed,scene,j+1,round(monotonic()-tic,1),round(base.memory_mib(),1),flush=True)
            strata.cache.clear()
            strata.labels.clear()
            strata.masks.clear()
    if ref or trajectories or len(clocks)!=276 or len(records)!=276*len(ARMS):
        raise ValueError('Incomplete original replay or trajectory checks')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',('scene','anchor','step','method',*stats.CM),records)
    stats.write(out/'tracks.csv.gz',(*prior.IDENTITY,*METRICS),tracks)
    stats.write(out/'timing.csv',('scene','anchor','step',*COST),clocks)
    summary = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
        seed=seed,checkpoint=meta['sha256'],windows=len(clocks),records=len(tracks),
        seconds=monotonic()-tic,threads=torch.get_num_threads(),peak_mib=base.memory_mib())
    (out/'run.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('checked',seed,len(clocks),len(tracks),round(summary['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v202/reflect'))
    cli.add_argument('--source',type=Path,default=Path('experiment_reports/v174/reflect'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    outer.m.initialize(0)
    torch.set_num_interop_threads(1)
    for seed in opt.seeds:
        run(opt.root,opt.source,seed)
