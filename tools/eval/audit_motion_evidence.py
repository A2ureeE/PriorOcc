"""Train-only falsification test of paired entry and departure evidence.

No fitted thresholds. A frozen RGB student provides two compact observations.
The physical fields and the pairwise scoring rule are independent of the GT.
We evaluate selected entries of that implicit cost volume at annotated tracks,
not the accuracy of a deployed matcher, occupancy detector or predictor.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_support as support

motion = support.motion
bench = motion.tr.bench
METHODS = ('match', 'entry', 'departure', 'paired', 'reverse', 'physical')
STEP = motion.STEP


def unpack(compact, tau=.05):
    """Invert the four-layer compression *before* resampling into the new ego frame."""
    if compact.ndim != 4 or compact.shape[1] != 71:
        raise ValueError('Expected B x 71 x Y x X')
    x = compact.float()
    layers = x[:, :20].unflatten(1, (4, 5))
    frac = layers[:, :, 0]
    # mass_k and the two visibility channels use different denominators.
    mass = tau * frac / (1 - frac.sum(1, keepdim=True)).clamp_min(1e-6)
    free, occluded = (.5 * layers[:, :, i].expm1() for i in (3, 4))
    # Keep all classes, without selecting the GT class or a predicted peak.
    return torch.cat([mass, free, occluded, x[:, 37:54], x[:, 54:71]], 1)


def fields(old, current, delta):
    """delta maps old ego to current ego. The tensors below are indexed [Y,X]."""
    if old.shape != current.shape or len(old) != 1:
        raise ValueError('Expected a single chronological pair')
    raw = torch.cat([old, torch.ones_like(old[:, :1])], 1)
    aligned = bench.warp_bev_se3(raw, delta)
    valid = aligned[0, -1] > .999
    def normalize(x):
        mass, free, occluded, mean, peak = x.split([4,4,4,17,17], 1)
        den = mass + free + occluded + .05
        # A missing or occluded layer supplies no free-space vote.
        p = (mean + peak).clamp_min(0)
        sem = (p / p.sum(1, keepdim=True).clamp_min(1e-8)).sqrt()
        return (mass/den, free/den, sem)
    m0, f0, s0 = normalize(aligned[:, :-1])
    m1, f1, s1 = normalize(current)
    data = torch.cat([m0, f0, m1, f1, s0, s1], 1)[0].permute(1,2,0).contiguous().cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite compact observations')
    return data, valid.cpu().numpy()


def score_pairs(dest, src):
    """Pairwise potentials for destination x and source y=x-displacement.

    Both endpoints are represented in today's ego axes, with the physical
    fields of *both* frames at each endpoint. Entry retains source-dependent
    semantic and layer compatibility. An entry-only constant cannot rank y.
    """
    now, before = dest[..., 8:12], src[..., :4]
    similarity = (dest[..., 33:50]*src[..., 16:33]).sum(-1)
    base = np.sqrt(now * before)
    a = np.sqrt(dest[..., 4:8])
    d = np.sqrt(src[..., 12:16])
    paired = (base*a*d).sum(-1)
    reverse = (base*np.sqrt(dest[..., 12:16]*src[..., 4:8])).sum(-1)
    return np.stack([base.sum(-1)*similarity, (base*a).sum(-1)*similarity,
                     (base*d).sum(-1)*similarity, paired*similarity,
                     reverse*similarity, paired], -1)


def offsets(displacement, moving):
    """Retrospective probe indices in XY cells. Keep 0 as an independent control."""
    dx, dy = displacement
    if moving:
        return np.array([[dx,dy],[-dx,-dy],[-dy,dx],[dy,-dx],[0,0]], dtype=int)
    # Attribute-stationary control versus four cardinal 0.8 m false moves.
    return np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])


def probes(data, valid, xy, delta):
    """Read only the audited hypotheses. All competitors share a spatial mask."""
    y = xy[:, None, :] - delta[None, :, :]
    h, w = valid.shape
    on_grid = ((y >= 0) & (y < [w,h])).all((1,2))
    y = y.clip([0,0], [w-1,h-1])
    keep = on_grid & valid[xy[:,1],xy[:,0]] & valid[y[...,1],y[...,0]].all(1)
    x, y = xy[keep], y[keep]
    dest = data[x[:,1],x[:,0]][:,None,:]
    src = data[y[...,1],y[...,0]]
    return keep, score_pairs(dest,src)


def tied_win(positive, negative):
    return (positive > negative).astype(float) + .5*(positive == negative)


def rank(scores, moving):
    """One equal-weight vote per matched track-frame, after averaging its pillars."""
    avg = scores.mean(0)
    pos, neg = avg[0], avg[1:4] if moving else avg[1:]
    result = {}
    for j, name in enumerate(METHODS):
        result[name+'_win'] = tied_win(pos[j],neg[:,j]).mean()
        result[name+'_tie'] = (pos[j] == neg[:,j]).mean()
        result[name+'_strict'] = float(pos[j] > neg[:,j].max())
        if moving:
            result[name+'_mirror'] = float(tied_win(pos[j],avg[1,j]))
            result[name+'_vs_static'] = float(tied_win(pos[j],avg[4,j]))
        else:
            result[name+'_false_move'] = float(neg[:,j].max() > pos[j])
    return result


def observed(world, frame, strata):
    """Evaluate a material point's *world location* in a different frame."""
    idx = motion.grid_index(world, strata.pose[frame])
    shape = strata.labels[frame].shape
    valid = ((idx >= 0) & (idx < shape)).all(1)
    flat = np.ravel_multi_index(idx.T, shape, mode='clip')
    valid &= strata.masks[frame].numpy().ravel()[flat]
    label = strata.labels[frame].numpy().ravel()[flat]
    return flat, valid & (label == 17)


def gt_support(world, prev_ids, now_box, old_box, t, p, strata):
    """Can the same material point satisfy the two free-space conditions?

    Diagnostic uses translation only. No future labels. Preserve repeated
    target voxels when the nearest old voxel is the same.
    """
    shift = np.subtract(now_box['translation'],old_box['translation'])
    source = world - shift
    _, free_before = observed(world,p,strata)
    _, free_now = observed(source,t,strata)
    ids, _ = observed(source,p,strata)
    previous = np.isin(ids,prev_ids,kind='sort')
    old_idx = motion.grid_index(source,strata.pose[p])
    previous &= ((old_idx >= 0) & (old_idx < strata.labels[p].shape)).all(1)
    enter = free_before & ~motion.inside(world,old_box)
    leave = free_now & ~motion.inside(source,now_box)
    return dict(voxels=len(world), previous_hit=int(previous.sum()),
                entered=int(enter.sum()), vacated=int((previous & leave).sum()),
                both_gt=int((previous & enter & leave).sum()))


def audit_frame(data, valid, t, p, strata, radius):
    previous = strata.tracks(p)
    ref = strata.pose[t]
    for track,(ids,world) in strata.tracks(t).items():
        now = strata.box[t][track]
        old = strata.box[p].get(track)
        status = now['status']
        if not status:
            continue
        base = dict(frame=t, previous=p, track=track, category=now['class_id'], status=status)
        if old is None:
            yield dict(base,reason='no_previous_box')
            continue
        partial = any(b['visibility_token'] in ('1','2') for b in (old,now))
        base.update(visibility='low' if partial else 'higher', previous_visible=int(track in previous))
        move = support.local(now['translation'],ref) - support.local(old['translation'],ref)
        delta = np.rint(move[:2]/STEP).astype(int)
        moving = status=='moving'
        base.update(dx=int(delta[0]), dy=int(delta[1]), distance_m=float(np.linalg.norm(move[:2])))
        if np.abs(delta).max() > radius:
            yield dict(base,reason='out_of_range')
            continue
        if moving and not delta.any():
            yield dict(base,reason='subcell')
            continue
        if not moving and delta.any():
            yield dict(base,reason='static_with_displacement')
            continue
        prev_ids = previous[track][0] if track in previous else np.array([],dtype=int)
        base.update(gt_support(world,prev_ids,now,old,t,p,strata))
        idx = np.stack(np.unravel_index(ids,strata.labels[t].shape),1)
        xy = np.unique(idx[:,:2],axis=0)
        keep, scores = probes(data,valid,xy,offsets(delta,moving))
        base.update(pillars=len(xy), common=int(keep.sum()))
        if not len(scores):
            yield dict(base,reason='outside_common_fov')
            continue
        base.update(rank(scores,moving))
        for name in ('match','entry','departure','paired','physical'):
            base[name+'_supported'] = int((scores[:,0,METHODS.index(name)] > 0).sum())
        yield dict(base,reason='ranked')


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        subsets = ['all']
        if 'previous_visible' in r:
            subsets += [r['visibility'], 'old_seen' if r['previous_visible'] else 'old_unseen']
        for subset in subsets:
            for scene in ('all',r['scene']):
                groups[r['seed'],scene,r['category'],r['status'],subset].append(r)
    for (seed,scene,c,status,subset), block in sorted(groups.items()):
        ranked = [r for r in block if r['reason']=='ranked']
        out = dict(seed=seed,scene=scene,category=c,status=status,subset=subset,tracks=len(block))
        for why in ('no_previous_box','out_of_range','subcell','static_with_displacement',
                    'outside_common_fov','ranked'):
            out[why] = sum(r['reason']==why for r in block)
        for key in ('voxels','previous_hit','entered','vacated','both_gt','pillars','common'):
            out[key] = sum(r[key] for r in ranked)
        if ranked:
            for key in ranked[0]:
                if key.endswith('_supported'):
                    out[key+'_pct'] = 100*sum(r[key] for r in ranked)/out['common']
                elif key.endswith(('_win','_strict','_tie','_mirror','_vs_static','_false_move')):
                    out[key+'_pct'] = 100*np.mean([r[key] for r in ranked])
        yield out


def compact(model,pack,i,device):
    pts = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],device)
    raw = model.depth_conv(pack['feats'][i].float().to(device))
    depth,ctx = raw[:,:bench.D_BINS],raw[:,bench.D_BINS:]
    dp,sv,alpha,u,v = model.lifter.forward_marginal(depth,ctx,None)
    _, state = bench.pv7.lift_compact_v7(
        pts, dp, ctx, None, model.vbasis, bench.GRID_CFG,
        lifter_pack=(sv,alpha,u,v,model.lifter), use_prior=True)
    return unpack(state)


def write(f,rows):
    writer = csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records, ids, _, strata = support.train_data()
    pack = torch.load(args.cache,map_location='cpu',weights_only=True)
    if ('segs' in pack or pack['gt_paths'] != [r['gt_path'] for r in records]
            or pack['scenes'] != [r['scene'] for r in records]):
        raise ValueError('Expected matching v86 RGB-only feature cache')
    rows, meta = [], {}
    for path in args.checkpoints:
        name, seed = path.stem.rsplit('_',1)
        info = json.loads((path.parent/'run.json').read_text())
        if (name!='Real_v86_surface' or int(seed) in meta or info['train']!=ids or
                info['args']['fold']!=5 or Path(info['args']['cache']).resolve()!=args.cache.resolve()):
            raise ValueError('Expected distinct surface students trained on the six training scenes')
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval().to(args.device)
        meta[int(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        last = None
        for i in ids:
            state = compact(model,pack,i,args.device)
            if last is not None and records[last]['scene']==records[i]['scene']:
                if last+1!=i or not pack['has_prev'][i]:
                    raise ValueError('Nonconsecutive observations')
                delta = pack['prev2cur'][i]
                np.testing.assert_allclose(delta.numpy(),records[i]['prev_to_cur'],atol=1e-4)
                data,valid = fields(history,state,delta)
                for r in audit_frame(data,valid,i,last,strata,args.radius):
                    rows.append(dict(seed=int(seed),scene=records[i]['scene'],**r))
            last,history = i,state
        print('Scored',path.name,flush=True)
    if not rows:
        raise ValueError('No tracks')
    args.out.mkdir(exist_ok=False,parents=True)
    with (args.out/'summary.csv').open('x',newline='') as f:
        write(f,list(summarize(rows)))
    with gzip.GzipFile(filename=str(args.out/'tracks.csv.gz'),mode='xb',mtime=0) as buf, \
            io.TextIOWrapper(buf,newline='') as f:
        write(f,rows)
    manifest = dict(checkpoints=meta,cache=str(args.cache),scenes=sorted({r['scene'] for r in rows}),
                    fold=5,radius_cells=args.radius,step_m=STEP,frames=len(ids),pairs=len(ids)-6,
                    direction='current_xy minus aligned_previous_xy', low_visibility_tokens=[1,2])
    (args.out/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--radius',type=int,default=16,help='Maximum displacement per XY axis in 0.4 m cells')
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
