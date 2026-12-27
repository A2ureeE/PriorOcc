"""Train-only intervention on archived v211 features. Forecast is the fixed rigid v207 control."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import low_v217 as low, prior_v217 as prior
from tools.eval import stream_v175 as stream, ego_motion, forecast_priorocc_mini as forecast

space, reg, require = low.space, prior.reg, prior.require
ref = prior.geom.ref


def samples(ds,per_scene):
    if not per_scene:
        return list(range(len(ds)))
    selected = []
    for scene in ds.ordered_scenes:
        ids = [i for i,s in enumerate(ds.scenes) if s == scene]
        require(0 < per_scene <= len(ids),'Missing training windows')
        loc = np.floor((np.arange(per_scene)+.5)*len(ids)/per_scene).astype(int)
        selected.extend(ids[j] for j in loc)
    return selected


def source_indices(shape,mask,pose):
    """Map current or forecast labels to current ray destinations. No future poses."""
    x,y,z = shape
    dest = np.flatnonzero(mask)
    if pose is None:
        return dest,dest
    offsets = forecast.warp(np.arange(x*y,dtype=np.int32).reshape(x,y),pose,fill=-1)
    origin = offsets.ravel()[dest//z]
    return dest,np.where(origin >= 0,origin*z+dest%z,-1)


def score(predictions,targets,motion):
    """A secondary diagnostic isolates supported positions lacking current camera supervision."""
    n = len(predictions)
    result = np.zeros((n,5,18,18),np.int32)
    missing = np.zeros((n,4,18,18),np.int32)
    old = targets[0][1].ravel()
    for step,(gt,mask) in enumerate(targets):
        dest,src = source_indices(gt.shape,mask & (gt < 18),motion[step] if step else None)
        joint = gt.ravel()[dest].astype(np.int32)*18
        invalid = src < 0
        hidden = ~invalid & ~old[src]
        for a,p in enumerate(predictions):
            guessed = p.ravel()[src]
            guessed[invalid] = 17
            bins = guessed + joint
            result[a,step] = np.bincount(bins,minlength=324).reshape(18,18)
            if step:
                missing[a,step-1] = np.bincount(bins[hidden],minlength=324).reshape(18,18)
    return result,missing


def summarize(preds,scenes,modes,tag):
    sums = stream.protocol['scores']
    rows = []
    for split in ['total',*sorted(set(scenes))]:
        keep = np.ones(len(scenes),bool) if split == 'total' else np.array(scenes) == split
        raw = preds[keep].sum(0,dtype=np.int64)
        require(np.array_equal(raw.sum(-1),np.broadcast_to(raw[:1].sum(-1),raw.shape[:-1])),
                'Target denominator changed')
        for mode,cm in zip(modes,raw):
            stats = [sums(step) for step in cm]
            summary = {k+'_avg':float(np.mean([z[k] for z in stats[-4:]])) for k in stats[0]}
            if len(cm)==5:
                summary.update({k+'_now':v for k,v in stats[0].items()})
            summary.update({k+'_2s':v for k,v in stats[-1].items()})
            rows.append(dict(subset=tag,split=split,mode=mode,anchors=int(keep.sum()),**summary))
    return rows


def save(path,rows):
    header = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=header,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def metrics(stats,device):
    # One device synchronization after all interventions for the frame.
    keys = list(stats[0][0])
    values = torch.stack([torch.stack([row[k].float() for k in keys]) for row, *_ in stats])
    result = []
    for (_,sites,total,below), row in zip(stats,values.cpu().numpy()):
        m = dict(zip(keys,map(float,row)))
        require(np.isfinite(row).all() and m['max_decomposition'] < .01,
                'Invalid visual intervention')
        m.update(sites=sites,dense_sites=total,below_sites=below,frames=1)
        result.append(m)
    return result


def check_values(outputs):
    budgets = set()
    for mode,values in outputs.items():
        if mode in low.SPARSE:
            budgets.add(values['sites'])
        if mode in ('native','rotate','reverse','flat',*low.SPARSE[1:]):
            require(values['max_error'] < 2.e-6, 'Lost source mass in '+mode)
    require(len(budgets)<=1, 'Unmatched sparse budget')
    if {'native','drop','gap','covered'}.issubset(outputs):
        require(outputs['native']['sites']+outputs['drop']['sites'] ==
                outputs['gap']['sites']+outputs['covered']['sites'], 'Gap partition mismatch')
    if {'native','drop','ground','other'}.issubset(outputs):
        require(outputs['native']['sites']+outputs['drop']['sites'] ==
                outputs['ground']['sites']+outputs['other']['sites'], 'Semantic partition mismatch')


def features_summary(table):
    for (split,mode),r in sorted(table.items()):
        require(r['native_sq']>0 and r['tail_sq']>0 and r['total']>0, 'Empty intervention')
        yield dict(split=split,mode=mode,**r,
                   reduction_pct=100.*(1.-r['sites']/r['dense_sites']),
                   tail_pct=100.*(1.-(r['dense_sites']-r['sites'])/r['below_sites']),
                   mass_pct=100.*r['preserved']/r['total'],
                   rel_l2_pct=100.*float(np.sqrt(r['delta_sq']/r['native_sq'])),
                   low_l2_pct=100.*float(np.sqrt(r['delta_sq']/r['tail_sq'])))


def inputs(args):
    ds,table,fpn,info = prior.load_training(args.root)
    coefficients,rows = prior.read(info,args.prior)
    model = ref.Reference(args.checkpoint)
    require(model.signature['checkpoint'] == info['origin'], 'Archive and model differ')
    device = args.device
    model = model.to(device)
    return ds,table,fpn,info,model,coefficients.to(device),rows.to(device)


def observation(table,fpn,info,model,coefficients,rows,ds,t,clock):
    device = model.depth.weight.device
    fold = info['fold'][ds.infos[t]['scene_name']]
    x = fpn[t].to(device)
    k = torch.from_numpy(table['K'][t:t+1]).to(device)
    pose = torch.from_numpy(table[clock][t:t+1]).to(device)
    geometry = space.frustum(k,pose)
    p,v = space.distributions(model,x)
    mask = prior.predict(x,coefficients[fold])
    return geometry,p,v,mask,rows[fold]


@torch.inference_mode()
def run(args):
    require(not args.out.exists() and args.modes[0]=='native' and len(set(args.modes))==len(args.modes),
            'Expected native first, unique modes and a fresh output location')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ds,table,fpn,identity,model,coefficients,rows = inputs(args)
    order = samples(ds,args.per_scene)
    records,counts,unknown = defaultdict(Counter),[],[]
    start = time.perf_counter()
    targets = lru_cache(maxsize=5)(ds._target)
    for position,j in enumerate(order):
        t = ds.indices[j]
        scene = ds.scenes[j]
        xyz,p,x,semantic,row = observation(table,fpn,identity,model,coefficients,rows,ds,t,args.clock)
        batch = low.Audit(xyz,p,x,semantic,row)
        predictions, stats = [], []
        for mode in args.modes:
            result = batch.apply(mode)
            if position == 0 and mode in low.SPARSE:
                direct = low.one_pass(xyz,p,x,mode,semantic,row)
                require((result.bev-direct).abs().max() <= .001*direct.abs().amax().clamp_min(1),
                        'Expected the equivalent single-pass sparse sum')
            stats.append((batch.metrics(result),result.sites,len(batch.below.depth)+len(batch.inside.depth),
                          len(batch.below.depth)))
            if not args.features_only:
                logits = model.spatial(result.bev)[0]
                # Bundle the finite-value check with the class predictions.
                pred = logits.argmax(-1).byte()
                predictions.append(torch.where(torch.isfinite(logits).all(-1),pred,255))
                del logits,pred
        numbers = dict(zip(args.modes,metrics(stats,args.device)))
        check_values(numbers)
        for mode,values in numbers.items():
            for key in ('total',scene):
                target = records[key,mode]
                for k,v in values.items():
                    if k.startswith('max_'):
                        target[k] = max(target[k],v)
                    else:
                        target[k] += v
        if not args.features_only:
            current = torch.stack(predictions).cpu().numpy()
            require(current.max()<18,'Invalid camera logits')
            path = ego_motion.predict(table['prev2cur'][t],table['gaps'][t],'acceleration')
            require(len(set(table['scenes'][t-2:t+5]))==1,'Wrong time support')
            expected = [targets(t+step) for step in range(5)]
            cm, hidden = score(current,expected,path)
            counts.append(cm)
            unknown.append(hidden)
        del batch,result,predictions,stats
        if position==0 or (position+1)%20==0:
            print(position+1,len(order),scene,round(time.perf_counter()-start,2),
                  [(r['mode'],round(r['rel_l2_pct'],2)) for r in features_summary(records)
                   if r['split']=='total' and r['mode'] in ('drop','two','energy','semantic')],flush=True)
    args.out.mkdir(parents=True)
    save(args.out/'features.csv',list(features_summary(records)))
    report = dict(identity=identity, indices=order, frames=len(order),modes=args.modes, clock=args.clock,
                  device=args.device, torch=str(torch.__version__),features_only=args.features_only)
    if not args.features_only:
        counts = np.stack(counts)
        unknown = np.stack(unknown)
        scenes = [ds.scenes[i] for i in order]
        summary = summarize(counts,scenes,args.modes,'all') + summarize(unknown,scenes,args.modes,'unseen_now')
        save(args.out/'scores.csv',summary)
        np.savez_compressed(args.out/'counts.npz', counts=counts, unseen=unknown,
                            tokens=np.array(ds.tokens)[order], scenes=np.asarray(scenes),
                            modes=np.array(args.modes))
        report.update(counts=reg.digest(args.out/'counts.npz'),scores=reg.digest(args.out/'scores.csv'))
        print([(q['mode'],round(q['mIoU_now'],4),round(q['mIoU_avg'],4)) for q in summary
               if q['subset']=='all' and q['split']=='total'])
    paths = [Path(__file__), Path(stream.JOINT), args.prior/'summary.json', args.out/'features.csv']
    paths += [Path(m.__file__) for m in (low,space,prior,prior.cache,ref,ego_motion,forecast)]
    report.update(sha256={p.name:reg.digest(p) for p in paths})
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


def parser():
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prior',type=Path,default=prior.OUTPUT)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--clock',choices=('lidar','public'),default='lidar')
    p.add_argument('--features-only',action='store_true')
    p.add_argument('--per-scene',type=int,default=0)
    p.add_argument('--modes',nargs='+',choices=low.MODES,default=list(low.MODES))
    return p


if __name__ == '__main__':
    run(parser().parse_args())
