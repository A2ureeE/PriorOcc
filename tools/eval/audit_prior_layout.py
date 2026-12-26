"""Can SegFormer subcell locations and neighbouring RGB depth choose the matching class?

Inspect training scenes only. Compare predicted score of two visible labelled
ray samples with the swapped assignment. Each unordered pair contributes once.
"""
import argparse
import csv
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval import priorocc_surface_pairs as surface


@torch.inference_mode()
def run(args):
    from collections import defaultdict
    pack, train, _, labels, masks = bench.load_mini(args.cache, 5)
    meta = torch.load(args.layout, map_location='cpu', weights_only=True)
    if meta['tokens'] != [Path(p).parent.name for p in pack['gt_paths']]:
        raise ValueError('Incorrect frame order')
    models = {}
    for ckpt in args.checkpoints:
        bench.verify_fold(ckpt, 5)
        name = ckpt.stem.rsplit('_', 1)[0]
        model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        models[ckpt.stem] = model.eval()
    totals = defaultdict(lambda: torch.zeros(6, dtype=torch.float64))
    for i in train:
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        pairs = surface.surface_pairs(pts, labels[i], masks[i], bench.GRID_CFG)
        px, da, db, a, b = pairs.unbind(1)
        q = bench.pv7.mapped_cityscapes(pack['segs'][i]).permute(0,2,3,1).reshape(-1,17)
        present = (q[px,a] > 0) & (q[px,b] > 0)
        for tag, m in models.items():
            raw = m.depth_conv(pack['feats'][i].float())
            prob, _, _, u, v = m.lifter.forward_marginal(raw[:, :88], raw[:, 88:])
            uv = bench.pv7.layout_factors(prob, meta['offsets'][i])
            prior = surface.assignment_margin(*uv, m.lifter.j_scale, pairs, 88, 704)
            old = surface.assignment_margin(u, v, m.lifter.j_scale, pairs, 88, 704)
            for label, select in [('all', a>=0), ('ped', (a==7)|(b==7)), ('car', (a==4)|(b==4)),
                                  ('far', torch.minimum(da,db)>=38), ('cycle', (a==2)|(b==2)|(a==6)|(b==6))]:
                for mode, score in (('layout',prior), ('visual',old),
                                    ('combined',old+prior), ('reverse',old-prior)):
                    for region, subset in (('all',select), ('both_png',select & present)):
                        x = score[subset]
                        cnt = torch.tensor([len(x), (x>0).sum(), (x<0).sum(), (x==0).sum(),
                                            torch.nn.functional.softplus(-x).sum(), x.sum()], dtype=torch.float64)
                        for scene in (pack['scenes'][i], 'all'):
                            totals[tag, scene, label, region, mode] += cnt
    with args.out.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['model','scene','subset','coverage','mode','n','correct','wrong','tied',
                    'correct_pct','pair_loss','mean_margin'])
        for key, counts in sorted(totals.items()):
            n, pos, neg, tie, loss, margin = counts.tolist()
            if not n:
                continue
            w.writerow([*key, int(n), int(pos), int(neg), int(tie), 100*pos/n, loss/n, margin/n])
    print('train frames', len(train), 'rows', len(totals))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoints', type=Path, nargs='+')
    cli.add_argument('--cache', type=Path, default=Path('work_dirs/mini_aligned.pt'))
    cli.add_argument('--layout', type=Path, default=Path('work_dirs/v98_layout.pt'))
    cli.add_argument('--out', type=Path, required=True)
    run(cli.parse_args())
