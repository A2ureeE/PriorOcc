"""Fit two small per-region movement gates on each v130 spatial training fold.

Only the four fitting scenes of that exact student may provide labels. The
other two scenes are never visited by the fitting stream. Each label is the
measured effect of moving one region through the frozen 17-class readout.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v174 as audit
from tools.eval.audit_path_motion import Strata
from tools.eval import cache_v174 as cache
from tools.eval import full_v174 as full
from tools.eval import proposal_v182 as prop
from tools.eval import sparse_v174 as sparse
from tools.eval import summarize_v169 as stats
from tools.eval import transfer_v182 as transfer

m = full.m
CLOCK = time.monotonic
KEYS = ('scene','anchor','step','group','columns','mass','geometry')
LABELS = ('tp','fp','changed','visible_affected','static_delta','joint_delta','static_loss','joint_loss')


@dataclass
class Forecast:
    i: int
    scene: str
    old: torch.Tensor
    now: torch.Tensor
    proposal: prop.Proposal
    motion: object
    duration: tuple


def inputs():
    """No ground-truth voxels, annotations, or scene-level fitted statistics."""
    pack = m.bench.input_cache(m.probe.CACHE,mmap=True)
    if {'segs','teacher','layout','subcell_labels'} & set(pack):
        raise ValueError('Expected the original image features')
    ids,_ = m.bench.scene_split(pack['scenes'],5)
    scenes,anchors = m.fp.tr.fc.chronology(pack,ids)
    if len(anchors)!=206 or set(scenes)!=set(m.SCENES):
        raise ValueError('Unexpected mini split')
    return SimpleNamespace(pack=pack,ids=ids,anchors=set(anchors),times=m.fp.frame_times(pack),
                           rgb_hash=audit.reach.replay.base.digest(m.probe.CACHE))


def with_targets(d,names):
    """Load only the active fold partition's camera masks, labels and boxes."""
    ids = [i for i in d.ids if d.pack['scenes'][i] in names]
    if len(set(names)) not in (2,4) or {d.pack['scenes'][i] for i in ids}!=set(names):
        raise ValueError('Only one side of the outer split is allowed')
    labels,masks = {},{}
    for i in ids:
        with np.load(d.pack['gt_paths'][i],allow_pickle=False) as gt:
            labels[i] = torch.from_numpy(gt['semantics'])
            masks[i] = torch.from_numpy(gt['mask_camera'].astype(bool))
    return SimpleNamespace(**vars(d),strata=Strata(d.pack,ids,labels,masks))


def partition(d,meta,fold,seed):
    fitting = sorted(set(m.SCENES)-set(m.FOLDS[fold]))
    held = sorted(m.FOLDS[fold])
    train = [i for i in d.ids if d.pack['scenes'][i] in fitting]
    anchors = [d.ids[j] for j in sorted(d.anchors) if d.pack['scenes'][d.ids[j]] in fitting]
    if (meta['fold']!=fold or meta['seed']!=seed or len(fitting)!=4
        or sorted(meta['test_scenes'])!=held or sorted(meta['train_scenes'])!=fitting
        or sorted(meta['train'])!=train or sorted(meta['train_anchors'])!=anchors
        or any(d.pack['scenes'][i]!=d.pack['scenes'][j] or j not in train
               for i in anchors for j in range(i-2,i+5))):
        raise ValueError('Training rows do not follow the spatial fold')
    return fitting,held,anchors


def restore(d,seed,fold):
    folder = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    meta = json.loads((folder/'student.json').read_text())['protocol']
    if meta['hashes'][str(m.probe.CACHE)]!=d.rgb_hash:
        raise ValueError('Changed original image feature archive')
    fitting,held,anchors = partition(d,meta,fold,seed)
    model,_,_ = cache.restore(d.pack,folder,fold,seed)
    head = m.fp.PathHead.restore('fixed_flux',json.loads((folder/'routes.json').read_text())).eval()
    source = [folder/p for p in ('student.pth','student.json','routes.json','heads.json')]
    source += [Path(p) for p in (__file__,sparse.__file__,prop.__file__,transfer.__file__,
                                 full.shape.__file__,full.change.__file__,m.tp.__file__,m.fp.__file__)]
    return model,head,fitting,held,anchors,{str(p):stats.digest(p) for p in source}


def stream(d,model,scenes):
    """No object annotations in this generator, including previous observations."""
    previous,last = None,None
    for j,i in enumerate(d.ids):
        scene = d.pack['scenes'][i]
        if scene not in scenes:
            continue
        if scene!=last:
            last,previous = scene,None
        feat = d.pack['feats'][i].float()
        s2e,K = d.pack['s2e'][i],d.pack['K'][i]
        pts = m.bench.make_frustum_ego(s2e,K,'cpu')
        with sparse.capture(model) as evidence:
            raw = model.forward_frame(feat,None,pts)[0][0].softmax(-1).half().contiguous()
        if len(evidence)!=1:
            raise ValueError('Expected one shared activation')
        now = m.tp.normalized(raw)
        clock = CLOCK()
        part,peak,xy = sparse.prepare(now,*evidence[0],s2e,K)
        prep = CLOCK()-clock
        del evidence,feat,pts
        current = part,peak
        if j in d.anchors:
            if previous is None or previous[0]!=i-1:
                raise ValueError('Missing one-frame visual history')
            gaps = [d.times[h]-d.times[h-1] for h in (i-1,i)]
            deltas = d.pack['prev2cur'][[i-1,i]].numpy()
            motion = m.fp.ego_motion.extrapolate(deltas,gaps,'acceleration')
            pose = m.fp.tr.fc.planar(deltas[-1])
            start = CLOCK()
            p = prop.propose(current,previous[1],pose,gaps[-1])
            elapsed = CLOCK()-start
            if not np.array_equal(p.xy,xy.numpy()):
                raise ValueError('Proposal lost a selected source')
            yield Forecast(i,scene,m.tp.normalized(previous[2]),now,p,motion,
                           (prep*1000,elapsed*1000,full.active_bytes(part)+part.index.nbytes+peak.nbytes))
        previous = i,current,raw


def targets(d,i,k):
    """After proposal formation, return target addresses for evaluation."""
    labels = d.strata.labels[i+k].flatten()
    keep = (d.strata.masks[i+k].flatten()&(labels<18)).nonzero().flatten()
    index = keep.numpy()
    regions = []
    for token,c,status,a,b in audit.observation(d,i,k):
        pos,neg = np.searchsorted(index,a),np.searchsorted(index,b)
        if not np.array_equal(index[pos],a) or not np.array_equal(index[neg],b):
            raise ValueError('Invalid region visibility')
        regions.append((token,c,status,pos,neg))
    return labels[keep].numpy(),keep,regions


def predict(obs,table,selected,head,k,patches):
    return torch.cat([m.tp.predict((obs.old,obs.now),table,t,head,k,patches)
                      for t in selected.split(16384)],1).numpy()


def counterfactual_check(obs,head,table,k,plan,selected,base,group,idx,after,j):
    gate = np.arange(plan.groups)==j
    patch = transfer.patch(obs.now,plan,gate,'forward')
    exact = predict(obs,table,selected,head,k,{'only':patch})
    reconstructed = base.copy()
    reconstructed[idx[group==j]] = after[group==j]
    if not np.array_equal(exact[0],base) or not np.array_equal(exact[1],reconstructed):
        raise ValueError('The isolated sparse readout disagrees with direct replay')
    return len(base)


def collect(d,obs,head,k,check):
    p = obs.proposal
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    plan = transfer.plan(obs.now,p,k)
    truth,keep,regions = targets(d,obs.i,k)
    base = predict(obs,table,keep,head,k,{})[0]
    group,idx,after = transfer.isolated(obs.old,obs.now,table,keep,head,plan)
    areas = [(a,b) for _,c,_,a,b in regions if c==4]
    labels = transfer.training_labels(truth,base,group,idx,after,areas,len(p.permit))
    mass = np.bincount(p.group,weights=plan.amount.sum(1).numpy(),minlength=plan.groups)
    active = np.flatnonzero(mass>0.)
    checks = 0
    if check and len(active):
        checks = counterfactual_check(obs,head,table,k,plan,keep,base,group,idx,after,int(mass.argmax()))
    tp = int(((truth==4)&(base==4)).sum())
    union = int(((truth==4)|(base==4)).sum())
    rows = []
    for g in active:
        if not p.permit[g]:
            raise ValueError('Motion without a permitted source')
        row = dict(scene=obs.scene,anchor=obs.i,step=k,group=int(g),columns=int((p.group==g).sum()),
                   mass=float(mass[g]),geometry=int(p.safe[g]))
        row.update({field:v[g].item() for field,v in labels.items()})
        row.update({field:float(x) for field,x in zip(prop.FIELDS,p.features[g])})
        rows.append(row)
    record = (obs.scene,obs.i,k,len(keep),tp,union,len(p.permit),int(p.permit.sum()),len(active),checks)
    return rows,record


def fit(rows,counts,k,fitting):
    items = [r for r in rows if r['step']==k]
    stats_by = [v for v in counts if v[2]==k]
    if not items or set(v[0] for v in stats_by)!=set(fitting) or any(r['scene'] not in fitting for r in items):
        raise ValueError('No fit data or wrong source scene')
    j = sum(v[4] for v in stats_by)/sum(v[5] for v in stats_by)
    x = np.asarray([[r[q] for q in prop.FIELDS] for r in items])
    u = np.asarray([r['tp']-j*r['fp'] for r in items])
    harm = np.array([r['joint_loss'] or r['static_loss'] for r in items],bool)
    models = {name:prop.fit(x,u,harm,name=='protect') for name in ('value','protect')}
    for r,target,guard in zip(items,u,harm):
        r.update(utility=float(target),guard=int(guard))
    return dict(baseline_iou=j,admitted=len(items),nonzero=int((u!=0).sum()),positive=int((u>0).sum()),
        guarded=int(harm.sum()),static_harm=sum(r['static_loss'] for r in items),
        paired_harm=sum(r['joint_loss'] for r in items),
        accepted={name:int(head.predict(x).sum()) for name,head in models.items()},
        models={name:head.data() for name,head in models.items()})


@torch.no_grad()
def run(d,root,seed,fold):
    out = root/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    start = CLOCK()
    model,head,fitting,held,anchors,inputs = restore(d,seed,fold)
    d = with_targets(d,fitting)
    rows,counts,seen = [],[],[]
    for j,obs in enumerate(stream(d,model,fitting)):
        if obs.i not in anchors or obs.scene not in fitting:
            raise ValueError('Holdout exposure')
        seen.append(obs.i)
        for k in (1,2):
            block,record = collect(d,obs,head,k,j%12==0)
            rows.extend(block)
            counts.append(record)
        if (j+1)%40==0:
            print('fit',seed,fold,j+1,round(CLOCK()-start,2),flush=True)
    if seen!=anchors or any(v[0] not in fitting for v in counts):
        raise ValueError('Training anchor schedule mismatch')
    heads = [fit(rows,counts,k,fitting) for k in (1,2)]
    out.mkdir(parents=True,exist_ok=False)
    stats.write(out/'frames.csv',('scene','anchor','step','sites','car_tp','car_union','groups',
                'permit','admitted','direct_checks'),counts)
    columns = (*KEYS,*prop.FIELDS,*LABELS,'utility','guard')
    stats.write(out/'targets.csv.gz',columns,([r[key] for key in columns] for r in rows))
    manifest = dict(held=held,fit=fitting,seed=seed,fold=fold,anchors=anchors,gates=heads,inputs=inputs,
        outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},threads=torch.get_num_threads(),
        torch=str(torch.__version__),seconds=CLOCK()-start,checks=sum(v[-1] for v in counts))
    (out/'gates.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('fitted',seed,fold,round(manifest['seconds'],2),[(g['admitted'],g['nonzero'],g['guarded'])
          for g in heads],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v182/fit'))
    cli.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=[0,1])
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    data = inputs()
    for seed in args.seeds:
        for fold in args.folds:
            run(data,args.out,seed,fold)
