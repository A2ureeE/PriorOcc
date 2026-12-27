"""All 17 classes, fixed_flux competition, one visual history or two.

The observed current posterior and the preceding posterior remain shared.
Only the current world path A can move. Two-stage evidence verification is
an exploratory control chosen after binary geometry measurements.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v174 as audit
from tools.eval import cache_v174 as cache
from tools.eval import change_v174 as change
from tools.eval import shape_v174 as shape
from tools.eval import summarize_v169 as stats

m = audit.m
ARMS = ('short','verify_one')
SIGNS = ('forward','reverse','unsigned')
NAMES = ('still',*(arm+'_'+s for arm in ARMS for s in SIGNS))
CLOCK = time.monotonic


def measure_changing(part,prior,current,previous,earlier,past):
    """The short branch is finished before referencing the second visual lag."""
    (_,pose,dt),(_,t2,delta2) = past
    start = CLOCK()
    if part.count:
        v = shape.match(part,prior,shape.profiles(part,np.eye(3)),pose,dt)[0]
    else:
        v = np.zeros((0,2))
    a = change.score(part,v[:,None,:],current,previous,pose,dt)[:,0]
    first = np.where((a>0.)[:,None],v,0.)
    second = CLOCK()
    b = change.score(part,v[:,None,:],current,earlier,t2,delta2)[:,0]
    both = np.where((b>0.)[:,None],first,0.)
    end = CLOCK()
    return (first,both),second-start,end-second


def prepare(obs,model,pack,now):
    # Reuse the upstream v130 descriptor to preserve the frozen experiment.
    # Its CPU cost is timed separately. This replay computes the depth neck
    # again; the inference design can reuse the corresponding activation.
    t = CLOCK()
    i = obs.i
    ctx = model.depth_conv(obs.feat)[:,m.bench.D_BINS:]
    desc = m.probe.descriptor(m.probe.old.columns(obs.raw),ctx,model.lifter.s_vis(ctx),
                              pack['s2e'][i],pack['K'][i])
    proj = CLOCK()
    label = now.argmax(-1)
    xy = (label==4).any(-1).nonzero()
    x,y = xy.T
    frame = dict(xy=xy.numpy(),label=label[x,y].numpy(),
                 scores=now[x,y][:,:,[4,7]].half().numpy(),camera=desc[0,4:-1,y,x].T.half().numpy())
    part = shape.components(frame,4)
    peak = now[...,4].amax(2).half().numpy()
    end = CLOCK()
    return part,peak,xy,proj-t,end-proj


def stage(now,xy,velocity,k):
    # Restrict the per-height debit to cars. The common capacity bound
    # conservatively counts both source classes before this restriction.
    start = CLOCK()
    velocity = torch.as_tensor(velocity,dtype=torch.float32)
    room = m.tp.matched_weight(now,xy,velocity,k,torch.ones(len(xy)))
    c = now[xy[:,0],xy[:,1]].argmax(-1)
    room *= c==4
    patches = {}
    for sign in SIGNS:
        patches[sign] = m.tp.shifted(now,xy,velocity,k,sign,room)
        if sign=='forward':
            elapsed = CLOCK()-start
    values = [x[2][v] for x in patches.values() for v in ('debit','delivered')]
    if not np.allclose(values,values[0],rtol=1.e-5,atol=1.e-5) or any(p[2]['outside'] for p in patches.values()):
        raise ValueError('Unequal transported mass')
    return patches,values[0],max(values)-min(values),elapsed


def readout(old,now,rawpair,table,head,k,patches,selected):
    scores = torch.cat([m.tp.predict((old,now),table,r,head,k,patches)
                        for r in selected.split(16384)],1)
    check = head.decide(m.fp.query(rawpair,table,selected[::257]),k)
    if not torch.equal(check,scores[0,::257]):
        raise ValueError('Readout mismatch')
    return scores.numpy(),len(check)


def assess(d,i,k,positions,pred,groups):
    for token,c,status,a,b in audit.observation(d,i,k):
        ia,ib = np.searchsorted(positions,a),np.searchsorted(positions,b)
        if not np.array_equal(positions[ia],a) or not np.array_equal(positions[ib],b):
            raise ValueError('Wrong masked target')
        groups.append(dict(scene=d.pack['scenes'][i],anchor=i,step=k,track=token,cls=c,status=status,
             entered=len(a) if len(b) else 0,vacated=len(b),target=0 if len(b) else len(a),
             student=np.column_stack([(pred[:,ia]==c).sum(1),(pred[:,ib]!=17).sum(1)])))


def baseline(path):
    with np.load(path/'counts.npz',allow_pickle=False) as z:
        hist = z['hist'][:,0].reshape(-1,18,18)
    frames = list(stats.read(path/'frames.csv'))
    if len(frames)!=len(hist):
        raise ValueError('Source frame mismatch')
    return {int(r['anchor']):cm for r,cm in zip(frames,hist)}


def observed(d,model,test):
    """One spatial prediction for each incoming image set."""
    for j,i in enumerate(d.ids):
        scene = d.pack['scenes'][i]
        if scene not in test:
            continue
        feat = d.pack['feats'][i].float()
        pts = m.bench.make_frustum_ego(d.pack['s2e'][i],d.pack['K'][i],'cpu')
        raw = model.forward_frame(feat,None,pts)[0][0].softmax(-1).half().contiguous()
        yield SimpleNamespace(i=i,j=j,scene=scene,feat=feat,raw=raw)


def active_bytes(part):
    # Only these component fields are consumed by profiles() and match()
    # on the previous time step. The other two are source-indexing aids.
    return sum(v.nbytes for v in (part.group,part.xy,part.weight,part.size,part.image))


@torch.no_grad()
def run_fold(d,seed,fold):
    path = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    model,_,_ = cache.restore(d.pack,path,fold,seed)
    head = m.fp.PathHead.restore('fixed_flux',json.loads((path/'routes.json').read_text())).eval()
    ref = baseline(path)
    last,prior,old,peak_history = None,None,None,[]
    groups,records,times = [],[],[]
    checks = 0
    for obs in observed(d,model,m.FOLDS[fold]):
        i = obs.i
        if obs.scene!=last:
            last,prior,old,peak_history = obs.scene,None,None,[]
        now = m.tp.normalized(obs.raw)
        part,peak,xy,prep,shape_time = prepare(obs,model,d.pack,now)
        if obs.j in d.anchors:
            if len(peak_history)!=2 or prior is None:
                raise ValueError('Historical evidence missing')
            begin = CLOCK()
            current = peak.astype(np.float32)
            first = peak_history[0].astype(np.float32)
            extra = CLOCK()
            earlier = peak_history[1].astype(np.float32)
            prev_ms,extra_ms = (extra-begin)*1000,(CLOCK()-extra)*1000
            vs,short,additional = measure_changing(part,prior,current,first,earlier,audit.histories(d,i))
            odom = m.fp.ego_motion.extrapolate(d.pack['prev2cur'][[i-1,i]].numpy(),
                            [d.times[i-1]-d.times[i-2],d.times[i]-d.times[i-1]],'acceleration')
            old_prob = m.tp.normalized(old)
            for k in (1,2):
                patches = {}
                stamps = []
                for arm,v in zip(ARMS,vs):
                    update,debit,spread,elapsed = stage(now,xy,v[part.group],k)
                    for key,val in update.items():
                        patches[arm+'_'+key] = val
                    stamps.extend((debit,spread,elapsed*1000))
                if ('still',*patches)!=NAMES:
                    raise ValueError('Mismatched interventions')
                table = m.fp.indices(odom,k,200,200,'cpu')
                # All transported probabilities have been decided. The
                # ground truth now selects only the sites to be scored.
                t = i+k
                label = d.strata.labels[t].flatten()
                selected = (d.strata.masks[t].flatten() & (label<18)).nonzero().flatten()
                pred,n = readout(old_prob,now,(old,obs.raw),table,head,k,patches,selected)
                checks += n
                cm = m.tp.confusion(label[selected].numpy(),pred).reshape(len(NAMES),18,18)
                if k==1 and not np.array_equal(cm[0],ref.pop(i)):
                    raise ValueError('Mismatch with v130 original confusion')
                records.append((seed,obs.scene,i,k,cm))
                assess(d,i,k,selected.numpy(),pred,groups)
                times.append((seed,obs.scene,i,k,prep*1000,shape_time*1000,prev_ms+short*1000,
                         extra_ms+additional*1000,active_bytes(part),part.index.nbytes,peak.nbytes,*stamps))
        prior,old = part,obs.raw
        peak_history = [peak]+peak_history[:1]
    if ref:
        raise ValueError('Missed a v130 anchor')
    return groups,records,times,checks


def export(root,seed,fold,groups,records,times,checks,elapsed):
    folder = root/f'{fold}_{seed}'
    folder.mkdir(exist_ok=False,parents=True)
    stats.write(folder/'tracks.csv.gz',(*audit.INFO,*(name+'_'+field for name in NAMES
             for field in ('hit','stale'))),((*[r[k] for k in audit.INFO],*r['student'].ravel()) for r in groups))
    stats.write(folder/'frames.csv',('seed','scene','anchor','step','descriptor_ms','component_ms',
        'match_ms','verification_ms','component_bytes','index_bytes','peak_bytes',
        *(name+'_'+q for name in ARMS for q in ('mass','spread','forward_ms'))),times)
    stats.write(folder/'counts.csv.gz',('seed','scene','anchor','step','method',*stats.CM),
        ((s,scene,i,k,name,*cm.ravel()) for s,scene,i,k,by in records for name,cm in zip(NAMES,by)))
    origin = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    source = [origin/f for f in ('student.pth','student.json','heads.json','routes.json','frames.csv','counts.npz')]
    source += [Path(p) for p in (__file__,cache.__file__,shape.__file__,audit.__file__,change.__file__,
                                  m.__file__,m.tp.__file__,m.fp.__file__)]
    manifest = dict(seed=seed,fold=fold,checks=checks,matching_v130_frames=len(records)//2,
         track_windows=len(groups),elapsed=elapsed,threads=torch.get_num_threads(),
         inputs={str(p):stats.digest(p) for p in source},
         outputs={p.name:stats.digest(p) for p in sorted(folder.iterdir())})
    (folder/'run.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('complete',seed,fold,len(records)//2,checks,round(elapsed,2),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v174/full'))
    cli.add_argument('--seeds',type=int,choices=(0,1),nargs='+',default=[0,1])
    cli.add_argument('--folds',choices=tuple(m.FOLDS),nargs='+',default=list(m.FOLDS))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    data = m.load_data()
    for seed in args.seeds:
        for fold in args.folds:
            t0 = CLOCK()
            result = run_fold(data,seed,fold)
            export(args.out,seed,fold,*result,CLOCK()-t0)
