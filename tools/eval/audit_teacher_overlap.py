"""How much PNG supervision actually reaches the unchanged v9 classifier?"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b


def counts(s, q):
    if s.shape != q.shape or q.ndim != 4:
        raise ValueError('Expected aligned 2D distributions')
    legal = s > 0
    mixed = legal.sum(1) > 1
    present = legal.any(1)
    teacher = q.sum(1) > .01
    both = present & teacher
    supported = (q * legal).sum(1)
    fill = teacher & ~present
    active = mixed & (supported > 0)
    stats = Counter(cells=teacher.numel(), surface=int(present.sum()), teacher=int(teacher.sum()),
                    both=int(both.sum()), fill=int(fill.sum()),
                    conflict=int((both & (supported == 0)).sum()),
                    overlap_single=int((both & ~mixed & (supported > 0)).sum()),
                    overlap_mixed=int(active.sum()),
                    mixed_mass=float(supported[active].double().sum()))
    if stats['teacher'] != sum(stats[k] for k in ('fill','conflict','overlap_single','overlap_mixed')):
        raise ValueError('Incorrect teacher partition')
    for i in (2,4,6,7,8,10,11):
        member = both & legal[:,i]
        stats[f'visible_{i}'] = int(member.sum())
        stats[f'absent_{i}'] = int((member & (q[:,i]==0)).sum())
    return stats


def run(out):
    torch.set_num_threads(1)
    pack, train, dev, gt, mask = b.load_mini(Path('work_dirs/mini_aligned.pt'),5)
    if set(train)&set(dev) or len(train)!=242:
        raise ValueError('Unexpected split')
    totals = defaultdict(Counter)
    for i in train:
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        s, _ = b.surface.surface_targets(pts,gt[i],mask[i],b.GRID_CFG)
        row = counts(s,b.pv7.mapped_cityscapes(pack['segs'][i]))
        totals['all'].update(row)
        totals[pack['scenes'][i]].update(row)
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['scene',*totals['all']])
        writer.writeheader()
        for scene, row in totals.items():
            writer.writerow(dict(scene=scene,**row))
    print(totals['all'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args().out)
