"""Localize CPU/CUDA discrepancies in fold-5 training hits and pair supervision.

The training loss consumes rows (pixel, da, db, ca, cb) with multiplicity.
Also compare named quadrant slots and simultaneous A/B reversal, since that
reversal preserves pair_margin. Neither comparison uses a net count alone.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.eval_real_nuscenes_mini import CAM_ORDER

QUADRANTS = ('TL', 'BL', 'TR', 'BR')


def high_precision_points(s2e, K):
    """Independent double-precision reference at the same nominal pixels."""
    d = b.D_MIN + (torch.arange(b.D_BINS, dtype=torch.float64) + .5) * b.D_STEP
    x = (torch.arange(b.FW, dtype=torch.float64) + .5) * b.DOWNSAMPLE - .5
    y = (torch.arange(b.FH, dtype=torch.float64) + .5) * b.DOWNSAMPLE - .5
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx))).flatten(1)
    rays = torch.linalg.solve(K.double(), pixels)
    rays = (s2e[:, :3, :3].double() @ rays).transpose(1, 2).reshape(-1, 1, b.FH, b.FW, 3)
    return rays * d[None, :, None, None, None] + s2e[:, None, None, None, :3, 3].double()


def samples(points, q, pixel, depth, labels, mask, grid):
    """Gather on the original device, including float-to-voxel quantization."""
    _, _, h, w, _ = points.shape
    center = points[:, :, 0, 0]
    dx, dy = (points[:, :, 0, 1] - center) * .25, (points[:, :, 1, 0] - center) * .25
    delta = torch.stack((-dx - dy, -dx + dy, dx - dy, dx + dy))
    cam = pixel // (h * w)
    xyz = points[cam, depth, pixel // w % h, pixel % w] + delta[q, cam, depth]
    ijk = torch.stack([((xyz[..., a] - grid[k][0]) / grid[k][2]).floor().long()
                       for a, k in enumerate('xyz')], -1)
    valid = torch.ones_like(depth, dtype=torch.bool)
    index = 0
    for coord, n in zip(ijk.unbind(-1), labels.shape):
        valid &= (coord >= 0) & (coord < n)
        index = n * index + coord.clamp(0, n - 1)
    cls = labels.flatten()[index].long().masked_fill(~valid, -1)
    visible = valid & mask.flatten()[index]
    return xyz, ijk, cls, visible


def first_sites(points, labels, mask, grid):
    d, y = b.surface.quadrant_hits(points, labels, mask, grid)
    pairs = b.surface.hit_pairs(d, y)
    q, pix = torch.meshgrid(torch.arange(4, device=d.device),
                            torch.arange(d.size(1), device=d.device), indexing='ij')
    _, ijk, cls, visible = samples(points, q, pix, d, labels, mask, grid)
    # first_hit returns depth 0 also when it never hits. Distinguish that
    # placeholder from an actual first-bin hit and an invisible obstruction.
    hit = (cls >= 0) & (cls != 17)
    if not torch.equal(y, cls.masked_fill(~(hit & visible & (cls < 17)), -1)):
        raise ValueError('Reconstructed first site differs from training supervision')
    return tuple(x.cpu() for x in (d, y, pairs, d.masked_fill(~hit, -1),
                                    ijk.masked_fill(~hit[..., None], -1)))


def slots(d, y):
    """Identity includes the two quadrants, which the loss rows omit."""
    a, z = torch.triu_indices(4, 4, 1)
    keep = (y[a] >= 0) & (y[z] >= 0) & (y[a] != y[z]) & (d[a] != d[z])
    rank, p = keep.nonzero(as_tuple=True)
    i, j = a[rank], z[rank]
    return {(pixel, l, r): (da, db, ca, cb)
            for pixel, l, r, da, db, ca, cb in
            torch.stack((p, i, j, d[i, p], d[j, p], y[i, p], y[j, p]), 1).tolist()}


def pair_delta(left, right):
    def rows(result):
        d, y, raw = result[:3]
        ids = slots(d, y)
        exact = Counter(tuple(row) for row in raw.tolist())
        if exact != Counter((p, *value) for (p, _, _), value in ids.items()):
            raise ValueError('Quadrant slots do not explain the actual loss rows')
        canonical = Counter((p, *sorted(((a, c), (z, t)))) for (p, _, _), (a, z, c, t) in ids.items())
        return ids, exact, canonical
    a, raw_a, canonical_a = rows(left)
    c, raw_c, canonical_c = rows(right)
    changes = [dict(pixel=p, quadrants=[QUADRANTS[i], QUADRANTS[j]], cpu=a.get((p, i, j)),
                    other=c.get((p, i, j))) for p, i, j in sorted(set(a) | set(c))
               if a.get((p, i, j)) != c.get((p, i, j))]
    shared = sum((raw_a & raw_c).values())
    equivalent = sum((canonical_a & canonical_c).values())
    return dict(cpu_pairs=len(a), other_pairs=len(c), net_other_minus_cpu=len(c) - len(a),
                common_rows=shared, cpu_only_rows=len(a) - shared, other_only_rows=len(c) - shared,
                common_up_to_reversal=equivalent, cpu_only_up_to_reversal=len(a) - equivalent,
                other_only_up_to_reversal=len(c) - equivalent,
                removed_slots=len(a.keys() - c.keys()), added_slots=len(c.keys() - a.keys()),
                replaced_slots=sum(a[k] != c[k] for k in a.keys() & c.keys())), changes


def site(point_set, indices, grid):
    points, labels, mask = point_set
    xyz, ijk, cls, visible = samples(points, *(i.to(points.device) for i in indices), labels, mask, grid)
    return [dict(xyz_m=r, voxel=u, cls=c, visible=v)
            for r, u, c, v in zip(xyz.tolist(), ijk.tolist(), cls.tolist(), visible.tolist())]


def compare_frame(cpu, other, reference, grid):
    """Report the first decision-changing bin, not the later hit on the missed ray."""
    one, two = (first_sites(*source, grid) for source in (cpu, other))
    counts, changes = pair_delta(one, two)
    d, y, _, hit, voxel = one
    d2, y2, _, hit2, voxel2 = two
    raw = (d != d2) | (y != y2)
    supervised = raw & ((y >= 0) | (y2 >= 0))
    changed = (hit != hit2) | (voxel != voxel2).any(-1)
    if (raw & ~changed).any():
        raise ValueError('Different targets on an identical first site')
    counts.update(rays=d.numel(), different_first_sites=int(changed.sum()),
                  different_raw_hits=int(raw.sum()), different_supervised_hits=int(supervised.sum()),
                  ignored_both=int((changed & (y < 0) & (y2 < 0)).sum()),
                  same_depth_same_label_different_voxel=int((changed & ~raw & (y >= 0)).sum()),
                  affected_pair_cells=len({r['pixel'] for r in changes}))
    q, p = changed.nonzero(as_tuple=True)
    if not len(q):
        return dict(counts=counts, causes={}, hits=[], pair_slots=changes)
    candidates = torch.stack((hit[q, p], hit2[q, p]))
    trigger = candidates.masked_fill(candidates < 0, cpu[0].size(1)).amin(0)
    positions = [site(s, (q, p, trigger), grid) for s in (cpu, other, reference)]
    hits, causes = [], Counter()
    _, _, h, w, _ = cpu[0].shape
    affected = {(item['pixel'], k) for item in changes for k in item['quadrants']}
    for idx, (j, pixel, at) in enumerate(zip(q.tolist(), p.tolist(), trigger.tolist())):
        l, r, ref = [arr[idx] for arr in positions]
        axes = [i for i in range(3) if l['voxel'][i] != r['voxel'][i]]
        if not axes:
            raise ValueError('No voxel boundary at differing first hit')
        cam, hw = divmod(pixel, h*w)
        row, col = divmod(hw, w)
        edge = row in (0, h-1) or col in (0, w-1)
        ground = any(x['cls'] in (11, 12, 13, 14) for x in (l, r))
        distances = {}
        for a in axes:
            k = 'xyz'[a]
            origin, _, step = grid[k]
            face = max(l['voxel'][a], r['voxel'][a])
            distances[k] = abs(ref['xyz_m'][a] - (origin + face * step)) * 1.e6
        tags = ['floor_' + ''.join('xyz'[i] for i in axes)]
        tags.append('same_coordinate_rounding' if all(l['xyz_m'][a] == r['xyz_m'][a] for a in axes)
                    else 'different_projected_coordinate')
        tags.append('reference_matches_cpu' if l['voxel'] == ref['voxel'] else
                    'reference_matches_other' if r['voxel'] == ref['voxel'] else 'reference_matches_neither')
        tags.extend(tag for tag, condition in (
            ('ground_class', ground), ('near_z0', abs(ref['xyz_m'][2]) <= .4),
            ('image_edge', edge), ('grid_edge', l['cls'] < 0 or r['cls'] < 0),
            ('pair_slot_changed', (pixel, QUADRANTS[j]) in affected),
            ('supervision_changed', bool(supervised[j, pixel]))) if condition)
        causes.update(tags)
        hits.append(dict(camera=CAM_ORDER[cam], pixel=pixel, row=row, col=col, quadrant=QUADRANTS[j],
                         cpu_first=[int(hit[j, pixel]), int(y[j, pixel])],
                         other_first=[int(hit2[j, pixel]), int(y2[j, pixel])],
                         trigger_bin=at, cpu=l, other=r, reference=ref,
                         boundary_distance_um=distances, tags=tags))
    return dict(counts=counts, causes=dict(causes), hits=hits, pair_slots=changes)


@torch.inference_mode()
def audit(cache, compare='cuda', frames=None):
    torch.set_num_threads(1)
    if compare not in ('cuda', 'cpu64'):
        raise ValueError('Expected CUDA or CPU double precision comparison')
    if compare == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    pack = b.input_cache(cache, mmap=True)
    train, _ = b.scene_split(pack['scenes'], 5)
    ids = train if frames is None else frames
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(train):
        raise ValueError('Use distinct fold-5 training frames')
    totals, causes, rows = Counter(), Counter(), []
    for i in ids:
        s2e, K = pack['s2e'][i], pack['K'][i]
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != pack['scenes'][i]:
            raise ValueError('Expected matching frame and GT scene')
        with np.load(path) as gt:
            labels = torch.from_numpy(gt['semantics'])
            mask = torch.from_numpy(gt['mask_camera'].astype(bool))
        cpu = b.make_frustum_ego(s2e, K, 'cpu'), labels, mask
        ref = high_precision_points(s2e, K), labels, mask
        other = (b.make_frustum_ego(s2e, K, 'cuda'), labels.cuda(), mask.cuda()) if compare == 'cuda' else ref
        row = compare_frame(cpu, other, ref, b.GRID_CFG)
        totals.update(row['counts'])
        causes.update(row['causes'])
        rows.append(dict(frame=i, scene=pack['scenes'][i], **row))
    return dict(fold=5, frames=len(ids), cache=str(cache), cpu='float32', other=compare,
                device=torch.cuda.get_device_name() if compare == 'cuda' else 'cpu',
                torch=str(torch.__version__), reference='CPU float64 with cached calibration',
                notes=['First arrays are [bin, visible class]. A missing bin or label is -1.',
                       'Pair slots contain [depth A, depth B, class A, class B].',
                       'Cause counts overlap. Image edge means an outer stride-16 cell.',
                       'Ground class means ID 11–14 at the trigger. near_z0 means |ego z| <= 0.4 m.'],
                counts=dict(totals), causes=dict(causes), by_frame=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    cli.add_argument('--compare', choices=['cuda', 'cpu64'], default='cuda')
    cli.add_argument('--frames', type=int, nargs='+')
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    report = audit(args.cache, args.compare, args.frames)
    print(json.dumps({k: v for k, v in report.items() if k != 'by_frame'}, indent=2))
    if args.out:
        with args.out.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
