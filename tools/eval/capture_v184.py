"""Freeze two RGB students on 206 train-only frames, before reading labels.

Geometry, 17-way distributions and declared candidates are selected from the
real lift. No teacher, occupancy target, or held-out image enters that path.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import share_v170 as base, city_supervision as city


p = base.p
GRID = p.bench.GRID_CFG
WORK = Path('work_dirs/v184_probe')
TEACHER = Path('work_dirs/v106_teacher.pt')
GAP = 4


def choose(depth, live, gap=GAP):
    """Most probable retained site, then strongest retained rival >= 2 m away.

    Return -1 when unsupported. Ties favor the smaller camera-depth index.
    """
    if depth.shape != live.shape or depth.ndim != 2 or live.dtype != torch.bool or gap <= 0:
        raise ValueError('Expected per-cell depth and selection')
    k = torch.arange(depth.shape[1])
    def peak(use):
        return depth.masked_fill(~use, -1.).argmax(1).masked_fill(~use.any(1), -1)
    first = peak(live)
    second = peak(live & ((k[None] - first[:, None]).abs() >= gap))
    return torch.stack((first, second), 1)


def student(x):
    """A label-independent feature export. Preserve absent candidates separately."""
    depth, idx = x['depth'], x['index']
    if (depth.shape != (4224, 88) or idx.shape != depth.shape
            or not torch.equal(x['actual'], x['raw']) or x['mean']):
        raise ValueError('Expected one ordinary six-camera posterior')
    live = idx >= 0
    candidate = choose(depth, live)
    accepted = candidate >= 0
    loc = torch.arange(len(depth))[:, None]
    depth_idx = candidate.clamp_min(0)
    site = idx[loc, depth_idx].clamp_min(0)
    mass = depth[loc, depth_idx]*accepted
    support = depth*live
    bins = torch.arange(depth.shape[1])
    band = torch.stack([(depth*((bins[None]-d[:, None]).abs() <= 1)).sum(1)
                        for d in candidate.T], 1)*accepted
    q = x['raw'][site] * accepted[:, :, None]
    average = x['avg'][site[:, 0]]*accepted[:, :1]
    mean = (depth*bins).sum(1)
    std = ((depth*(bins-mean[:, None]).square()).sum(1)).sqrt()
    entropy = -(depth*depth.clamp_min(1.e-30).log()).sum(1)
    if ((site[accepted] != idx[loc, depth_idx][accepted]).any()
            or (mass[accepted] < 1./88 - 1.e-6).any()):
        raise ValueError('Missing or unsupported predicted slot')
    profile = torch.stack((mean/88., std/88., entropy/np.log(88), live.float().mean(1),
                           support.sum(1), depth.amax(1), depth.argmax(1).float()/88.), 1)
    return dict(anchor=x['anchor'], average=average, q=q, candidate=candidate.short(),
                mass=mass, band=band, profile=profile, _accepted=support)


def landing(points, gt, visible, candidate, grid=GRID):
    """Sample the actual central landing. Unknown remains distinct from empty."""
    rays = points.movedim(1, -2).reshape(-1, points.shape[1], 3)
    if len(rays) != len(candidate) or gt.shape != visible.shape or gt.ndim != 3:
        raise ValueError('Invalid landing or labels')
    chosen = rays[torch.arange(len(rays))[:, None], candidate.long().clamp_min(0)]
    return query(chosen, gt, visible, candidate >= 0, grid)


def query(chosen, gt, visible, good, grid):
    coords = []
    for axis, key in enumerate('xyz'):
        left, _, step = grid[key]
        ix = ((chosen[..., axis]-left)/step).floor().long()
        if ((ix[good] < 0) | (ix[good] >= gt.shape[axis])).any():
            raise ValueError('Selected site outside voxel bounds')
        coords.append(ix.clamp(0, gt.shape[axis]-1))
    label = gt[tuple(coords)].long()
    return label.masked_fill(~good | ~visible[tuple(coords)].bool() | (label >= 18), -1).to(torch.int8)


def exposure(points, gt, visible, accepted, grid=GRID):
    """How many retained sites of every pixel land on known occupancy?

    Use every accepted center, including low-mass runners, and count
    collisions multiplicatively. Unknown is not counted as free.
    """
    n = len(accepted)
    pix, depth = torch.where(accepted > 0)
    rays = points.movedim(1, -2).reshape(-1, points.shape[1], 3)
    if rays.shape[:-1] != accepted.shape or (accepted < 0).any():
        raise ValueError('Unaligned accepted sites')
    all_points = torch.ones_like(pix, dtype=torch.bool)
    label = query(rays[pix, depth], gt, visible, all_points, grid)
    mass = accepted[pix, depth].double()
    known = label >= 0
    moving = (label[:, None].long() == torch.tensor(city.DYNAMIC)[None]).any(1)
    out = {}
    for name, use in (('live', all_points), ('visible', known),
                      ('occupied', known & (label < 17)), ('dynamic', moving)):
        out[name+'_count'] = torch.bincount(pix[use], minlength=n).byte()
        out[name+'_mass'] = torch.zeros(n, dtype=torch.float64).index_add_(
            0, pix[use], mass[use]).float()
    if (not torch.equal(out['live_count'].long(), (accepted > 0).sum(1))
            or (out['live_mass']-accepted.sum(1)).abs().max() > 1.e-6):
        raise ValueError('Sky exposure did not cover the entire retained lift')
    return out


def sky_fields(teacher):
    """Keep cached sky probabilities before any nuScenes class mapping."""
    hard, soft = teacher
    if (soft.shape != (6, 19, 32, 88) or soft.shape != hard.shape
            or not torch.isfinite(soft).all() or (hard.sum(1) != 64).any()
            or (soft.float().sum(1)-1.).abs().max() > .002):
        raise ValueError('Invalid 19-class teacher')
    def pack(p):
        return torch.stack([p[:, 10, y::2, x::2].reshape(-1).float()
                            for x in (0, 1) for y in (0, 1)], 1)
    sky4 = pack(soft)
    return dict(sky4=sky4, sky=sky4.mean(1), sky_hard=pack(hard).mean(1)/64.)


def truth(frame, row):
    gt, mask = row['gt'][0], row['mask'][0]
    d, c = p.bench.surface.quadrant_hits(frame.points, gt, mask, GRID)
    dc, cc = p.bench.surface.first_hit(frame.points, gt, mask, GRID)
    return dict(hd=d.T.byte(), hc=c.T.to(torch.int8), center_d=dc.byte(), center_c=cc.to(torch.int8))


def digest_labels(values):
    h = hashlib.sha256()
    for k in ('hd', 'hc', 'center_d', 'center_c'):
        h.update(memoryview(values[k].contiguous().numpy()))
    return h.hexdigest()


def frame_for(row):
    return p.ar.adapter.SpatialFrame(
        p.ar.adapter.normalize_views(row['rgb'][1:2], 'cpu'),
        p.ar.adapter.frustum(row['s2e'][1:2], row['K'][1:2], 'cpu'), None)


def captures(models, mode, current, check=False):
    if mode == 'reflect':
        return [student(p.evidence(m, current)) for m in models]
    # Both 'before' checkpoints are verified against the same original
    # encoder by p.frozen. Reuse its identical image features within a frame.
    feat = models[0].encoder.encode(current.rgb, return_scales=False)
    result = []
    for m in models:
        with patch.object(m.encoder, 'encode', return_value=feat):
            found = student(p.evidence(m, current))
        if check:
            verify = student(p.evidence(m, current))
            if not all(torch.equal(found[k], verify[k]) for k in found):
                raise ValueError('Initial encoding reuse changed derived features')
        result.append(found)
    return result


@torch.inference_mode()
def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == WORK):
        raise ValueError('CPU only and separate smoke cache required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    sources = p.sources()
    for path in (Path(base.__file__), Path(city.__file__), Path(__file__)):
        sources[str(path.resolve().relative_to(Path.cwd()))] = p.ar.digest(path)
    pack, data, scenes = base.train_only()
    train, _ = p.bench.scene_split(pack['scenes'], 5)
    teacher, teacher_sha = city.load(TEACHER, train, pack['gt_paths'])
    if json.loads(Path('experiment_reports/v106_teacher_cache.json').read_text())['names'][10] != 'sky':
        raise ValueError('Wrong Cityscapes sky index')
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        start = p.now()
        out = args.out/mode
        out.mkdir(exist_ok=False)
        models, metas = zip(*(p.frozen(mode, seed) for seed in (0, 1)))
        if any(sorted(meta['train_scenes']) != scenes for meta in metas):
            raise ValueError('Wrong warm start')
        if mode == 'before' and any(not torch.equal(x, y) for x, y in zip(
                models[0].encoder.state_dict().values(), models[1].encoder.state_dict().values())):
            raise ValueError('Different initial encoders')
        outputs, frames = {}, []
        for scene in scenes:
            ids = [i for i in data.ids if pack['scenes'][i] == scene]
            if args.smoke:
                ids = ids[:1]
            print(p.now(), 'begin', mode, scene, len(ids), flush=True)
            chunks = []
            for i in ids:
                row = data.rows[i]
                path = Path(pack['gt_paths'][i])
                if path.parent.name != row['token'] or path.parent.parent.name != scene:
                    raise ValueError('Training target, token or scene mismatch')
                image = frame_for(row)
                # No ground-truth or SegFormer input to the frozen encoders.
                estimates = captures(models, mode, image, not frames)
                labels = truth(image, row)
                labels.update(sky_fields(teacher[i]))
                for item in estimates:
                    item.update(exposure(image.points, row['gt'][0], row['mask'][0],
                                         item.pop('_accepted')))
                record = {k: torch.stack([a[k] for a in estimates]) for k in estimates[0]}
                record['land'] = torch.stack([landing(image.points, row['gt'][0], row['mask'][0],
                                                       a['candidate']) for a in estimates])
                chunks.append({**record, **labels})
                frames.append(dict(index=i, scene=scene, token=row['token'], labels=digest_labels(labels),
                                   hits=int((labels['hc'] >= 0).sum())))
                del image, estimates, labels
            file = out/(scene+'.npz')
            with file.open('xb') as f:
                np.savez(f, ids=np.array(ids), **{k: torch.stack([r[k] for r in chunks]).numpy() for k in chunks[0]})
            outputs[file.name] = p.ar.digest(file)
            del chunks
            print(p.now(), 'done', scene, len(frames), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
        if not args.smoke and sorted(f['index'] for f in frames) != sorted(data.ids):
            raise ValueError('Missing or duplicated training observations')
        report = dict(start=start, end=p.now(), smoke=args.smoke, mode=mode, argv=sys.argv,
                      device='cpu', threads=torch.get_num_threads(), torch=str(torch.__version__),
                      numpy=np.__version__, python=sys.version, peak_rss_kib=resource.getrusage(
                          resource.RUSAGE_SELF).ru_maxrss, sources=sources,
                      models=[m['sha256'] for m in metas], windows=metas[0]['windows'],
                      scenes=scenes, gap=GAP, frames=frames, outputs=outputs,
                      teacher_sha=teacher_sha, dynamic=city.DYNAMIC)
        with (out/'manifest.json').open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
        del models, metas


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=WORK)
    ap.add_argument('--modes', choices=('reflect', 'before'), nargs='+', default=['reflect', 'before'])
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
