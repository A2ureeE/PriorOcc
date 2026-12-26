"""Train-only boundary diagnostic for the frozen 19-class camera teacher.

TV >= 0.5 is fixed in advance. Report AUROC, positive prevalence, precision,
recall and false-positive rate. A pair is one trial. Same-cell pairs share
quadrants and are correlated. This is not evidence of downstream IoU gain.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.generate_2d_seg_labels import CITYSCAPES_TO_NUSCENES

METHODS = ('soft19', 'hard19', 'hard17', 'soft19_shift', 'soft19_rotate')
THRESHOLD = .5
GAP = 4


def pair_tv(q):
    """Six unordered pairs of stride-8 cells within each stride-16 camera cell."""
    quadrants = bench.subcell.quadrants(q).permute(1, 0, 3, 4, 2).reshape(4,-1,q.size(1))
    i, j = torch.triu_indices(4,4,1)
    return .5*(quadrants[i]-quadrants[j]).abs().sum(-1)


def scores(soft, hard):
    """Teacher-only scores. No occupancy label, hit depth or pose is input."""
    if soft.ndim != 4 or soft.size(1) != 19 or hard.shape != soft.shape:
        raise ValueError('Expected two matching 19-channel probability/count maps')
    n, _, h, w = soft.shape
    q = soft.float()
    if (not torch.isfinite(q).all() or (q < 0).any() or (q.sum(1)-1).abs().max() > .002
            or (hard.sum(1) != 64).any()):
        raise ValueError('Invalid teacher probability or count mass')
    q = q/q.sum(1, keepdim=True)
    hard = hard.float()/64
    mapped = q.new_zeros(n,17,h,w)
    for source, target in CITYSCAPES_TO_NUSCENES.items():
        if target != 255:
            mapped[:, target] += hard[:, source]
    mapped = bench.pv7.mapped_cityscapes(mapped)
    ok = bench.subcell.quadrants(mapped).sum(2).transpose(0,1).reshape(4,-1) > 0
    i,j = torch.triu_indices(4,4,1)
    # Wrong-location controls preserve pair distance. Shift one whole cell
    # right without crossing a row/view. Rotate TL,BL,TR,BR inside the cell.
    tv = pair_tv(q)
    shifted = tv.reshape(6,n,h//2,w//2).roll(-1,-1)
    shifted[..., -1] = torch.nan
    turn = torch.tensor([1,3,0,2])
    indices = torch.zeros(4,4,dtype=torch.long)
    indices[i,j] = indices[j,i] = torch.arange(6)
    rotated = tv[indices[turn[i],turn[j]]]
    values = torch.stack((tv,pair_tv(hard),pair_tv(mapped),shifted.reshape_as(tv),rotated), -1)
    return values.numpy(), (ok[i] & ok[j]).numpy()


def outcomes(hits):
    depth, label = (x.numpy() for x in hits)
    i,j = np.triu_indices(4,1)
    valid = (label[i] >= 0) & (label[j] >= 0)
    return valid, (label[i] != label[j]), (np.abs(depth[i]-depth[j]) >= GAP)


def within_auc(values, valid, truth):
    """Macro average over cells with both edge and non-edge pairs."""
    use = (valid & truth).any(0) & (valid & ~truth).any(0)
    v = values[:,use]
    pos = (valid & truth)[:,use]
    neg = (valid & ~truth)[:,use]
    a, b, cell = np.nonzero(pos[:,None,:] & neg[None,:,:])
    left, right = v[a,cell], v[b,cell]
    wins = (left > right) + .5*(left == right)
    per_cell = pos.sum(0)*neg.sum(0)
    return int(use.sum()), (wins/per_cell[cell,None]).sum(0)


def summarize(score, truth):
    """Tie-aware AUROC on raw distances. No threshold search."""
    pos, neg = score[truth], score[~truth]
    p, n = len(pos), len(neg)
    tp, fp = int((pos >= THRESHOLD).sum()), int((neg >= THRESHOLD).sum())
    auc = None
    if p and n:
        order = np.sort(neg)
        rank = np.searchsorted(order,pos) + np.searchsorted(order,pos,side='right')
        auc = float(rank.mean()/(2*n))
    def ratio(a,b):
        return a/b if b else None
    return dict(pairs=p+n, positive=p, negative=n, prevalence=ratio(p,p+n), auroc=auc,
                threshold=THRESHOLD, tp=tp, fp=fp, recall=ratio(tp,p), fpr=ratio(fp,n),
                precision=ratio(tp,tp+fp))


def frame(soft, hard, hits):
    values, mapped = scores(soft, hard)
    valid, semantic, depth = outcomes(hits)
    common = valid & mapped & np.isfinite(values[:,:,3])
    paired = {key:within_auc(values,common,target) for key,target in
              [('semantic',semantic), ('depth',depth)]}
    return (values[valid], mapped[valid], common[valid], semantic[valid], depth[valid]), paired


def report(scene, examples, paired):
    values, mapped, common, semantic, depth = (np.concatenate(parts) for parts in zip(*examples))
    all_pairs = np.ones(len(values),bool)
    for support, available in [('common',common), ('all',all_pairs), ('unmapped',~mapped)]:
        # Unmapped hard labels do not imply agreement. Compare 17-way
        # distances only on pairs with actual mapped evidence on BOTH sides.
        methods = METHODS if support=='common' else METHODS[:2]
        for task, truth, subsets in (
                ('semantic',semantic, [('gap_lt4',~depth),('gap_ge4',depth)]),
                ('depth',depth, [('same_class',~semantic),('different_class',semantic)])):
            for stratum, subset in [('all',all_pairs), *subsets]:
                use = available & subset
                y = truth[use]
                for k, method in enumerate(methods):
                    score = values[use,k]
                    if not np.isfinite(score).all():
                        raise ValueError('Missing evidence in a paired contrast')
                    cells, local = None, None
                    if support == 'common' and stratum == 'all':
                        cells, wins = paired[task]
                        local = wins[k]/cells if cells else None
                    yield dict(scene=scene, support=support, target=task, stratum=stratum,
                               method=method, gt_pairs=len(values), support_pairs=int(available.sum()),
                               **summarize(score,y), mixed_cells=cells, within_cell_auroc=local)


def check(cache, pack):
    train, _ = bench.scene_split(pack['scenes'],5)
    if len(train) != 242 or cache['train'] != train:
        raise ValueError('Expected fold 5 training frames only')
    if cache['tokens'] != [Path(pack['gt_paths'][i]).parent.name for i in train]:
        raise ValueError('Unmatched camera frame identities')
    for name, dtype in [('soft',torch.float16), ('hard',torch.uint8)]:
        data = cache[name]
        if data.shape != (len(train),6,19,32,88) or data.dtype != dtype:
            raise ValueError('Unexpected teacher shape or dtype')
    return train


@torch.inference_mode()
def run(teacher, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    manifest = Path('experiment_reports/v106_teacher_cache.json')
    if teacher.resolve() == Path('work_dirs/v106_teacher.pt').resolve() and manifest.is_file():
        with teacher.open('rb') as f:
            digest = hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b''):
                digest.update(block)
        if digest.hexdigest() != json.loads(manifest.read_text())['cache_sha256']:
            raise ValueError('Teacher cache digest mismatch')
    cache = torch.load(teacher, weights_only=True, map_location='cpu', mmap=True)
    pack = bench.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    train = check(cache, pack)
    examples = defaultdict(list)
    paired = defaultdict(lambda: defaultdict(lambda: [0,np.zeros(len(METHODS))]))
    for row, i in enumerate(train):
        scene = pack['scenes'][i]
        if not examples[scene]:
            print('Training scene',scene,flush=True)
        points = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i], allow_pickle=False) as data:
            gt = torch.from_numpy(data['semantics'])
            mask = torch.from_numpy(data['mask_camera'].astype(bool))
        hits = bench.surface.quadrant_hits(points,gt,mask,bench.GRID_CFG)
        events, local = frame(cache['soft'][row], cache['hard'][row], hits)
        for scope in (scene,'all'):
            examples[scope].append(events)
            for key, (n, wins) in local.items():
                paired[scope][key][0] += n
                paired[scope][key][1] += wins
    rows = [r for scope in examples for r in report(scope, examples[scope], paired[scope])]
    with out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote',out,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--teacher', type=Path, default=Path('work_dirs/v106_teacher.pt'))
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v106_teacher_edges.csv'))
    args = cli.parse_args()
    run(args.teacher, args.out)
