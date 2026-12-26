"""Held-out sub-ray diagnostics. GT is only queried after predicting the ray distributions."""
import argparse
import csv
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.priorocc_surface_pairs import pair_margin, surface_pairs


def both_live(dp, points, pairs, grid):
    """Check the actual mass threshold and spatial crop on *central* rays."""
    live = dp > 1. / dp.shape[1]
    live.scatter_(1, dp.argmax(1, keepdim=True), True)
    for a, key in enumerate('xyz'):
        lo, hi, _ = grid[key]
        live &= (points[..., a] >= lo) & (points[..., a] < hi)
    keep = live.movedim(1, -1).reshape(-1, dp.shape[1])
    cell, da, db = pairs[:, :3].T
    return keep[cell, da] & keep[cell, db]


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, _, ids, labels, masks = bench.load_mini(args.cache, args.fold)
    models = {}
    for path in args.checkpoints:
        bench.verify_fold(path, args.fold)
        name = path.stem.rsplit('_', 1)[0]
        if name not in bench.STUDENT_VARIANTS or path.stem in models:
            raise ValueError('Expected unique student checkpoints')
        m = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
        if m.requires_prior:
            raise ValueError('This test expects RGB-only priors')
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models[path.stem] = m.eval().cuda()
    totals = {}
    with args.out.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['checkpoint','frame','scene','subset','pairs','correct','ties','nll_sum'])
        for i in ids:
            feat = pack['feats'][i].float().cuda()
            points = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
            preds = {}
            for name, m in models.items():
                raw = m.depth_conv(feat)
                dp, _, _, u, v = m.lifter.forward_marginal(raw[:, :bench.D_BINS], raw[:, bench.D_BINS:])
                if m.variant in bench.SCALE_STUDENTS and m.variant!='Real_v101_pooled':
                    if 'subcell_labels' in pack or 'segs' in pack:
                        raise ValueError('Teacher labels must not be loaded by this audit')
                    _,fine,coarse = bench.frame_features(pack,i,'cuda',m.variant)
                    du,dv = bench.subcell.factors(*m.subcell(fine,coarse))
                    preds[name+'/zero_match'] = dp,u,v
                    u,v = torch.cat((u,du),1),torch.cat((v,dv),1)
                preds[name] = dp, u, v
            pairs = surface_pairs(points, labels[i].cuda(), masks[i].cuda(), bench.GRID_CFG)
            live = {name: both_live(dp, points, pairs, bench.GRID_CFG) for name, (dp, _, _) in preds.items()}
            common = torch.stack(list(live.values())).all(0)
            for name, (dp, u, v) in preds.items():
                score = pair_margin(u, v, models[name.split('/')[0]].lifter, pairs, dp.size(1), feat.size(2)*feat.size(3))
                if not torch.isfinite(score).all():
                    raise ValueError('Nonfinite assignment scores')
                for subset, s in [('all', score), ('live', score[live[name]]), ('common', score[common])]:
                    stats = torch.stack((s.new_tensor(s.numel()), (s>0).sum(), (s==0).sum(),
                                         F.softplus(-s).sum())).double().cpu()
                    writer.writerow([name, i, pack['scenes'][i], subset, *stats.tolist()])
                    key = name, subset
                    totals[key] = totals.get(key, 0) + stats
    for (name, subset), vec in totals.items():
        n, correct, ties, nll = vec.tolist()
        print(name, subset, int(n), 'accuracy', round((correct+.5*ties)/n, 5) if n else None,
              'NLL', round(nll/n, 5) if n else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    run(ap.parse_args())
