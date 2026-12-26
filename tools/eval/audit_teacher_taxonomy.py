"""Isolate teacher label coverage from agreement on shared taxonomy.

Compare the legacy and filtered *same* PNG cells. Training split only.
The visible 3D first surface is a proxy, not a 2D ground truth mask.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.decompose_priorocc_iou import NAMES
from tools.generate_2d_seg_labels import CITYSCAPES_TO_NUSCENES as TABLE

COMMON = sorted(set(TABLE.values()) - {255})


def partition(surface, q):
    valid = surface.sum(1)>0
    png = q.sum(1)>.01
    both = valid & png
    inside = surface[:,COMMON].sum(1)>0
    unsupported_only = both & ~inside
    shared_only = both & ~(surface[:,[i for i in range(17) if i not in COMMON]].sum(1)>0)
    disjoint = both & ((surface*q).sum(1)==0)
    single = (surface>0).sum(1)==1
    peak = q.argmax(1,keepdim=True)
    wrong = both & (surface.gather(1,peak).squeeze(1)==0)
    result = dict(visible=valid,teacher=png,both=both,disjoint=disjoint,
                  unsupported_only=unsupported_only,wrong_peak=wrong,
                  disjoint_unsupported=disjoint & unsupported_only,disjoint_shared=disjoint & inside,
                  shared_only=shared_only,disjoint_shared_only=disjoint & shared_only,
                  shared_single=shared_only & single,disjoint_shared_single=disjoint & shared_only & single)
    for c in range(17):
        cells = both & (surface[:,c]>0)
        result[f'c{c}_cells'] = cells
        result[f'c{c}_no_mass'] = cells & (q[:,c]==0)
        result[f'c{c}_top'] = cells & (peak.squeeze(1)==c)
    return {k:int(v.sum()) for k,v in result.items()}


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack, tr, va, gt, mask = b.load_mini(Path('work_dirs/mini_aligned.pt'),5)
    if len(tr)!=242 or set(tr)&set(va):
        raise ValueError('Wrong training split')
    from collections import Counter
    totals = defaultdict(Counter)
    for i in tr:
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        s,_ = b.surface.surface_targets(pts,gt[i],mask[i],b.GRID_CFG)
        raw = pack['segs'][i].float()
        current = b.pv7.mapped_cityscapes(raw)
        removed = (raw[:,8:10].sum(1)>0)
        switch = raw.argmax(1)!=current.argmax(1)
        for policy, q in [('raw',raw),('v103',current)]:
            counts = partition(s,q)
            counts.update(removed_present=int(removed.sum()), changed_top=int((switch&removed).sum()),
                          removed_only=int((removed&(current.sum(1)==0)).sum()))
            for scene in ('all',pack['scenes'][i]):
                totals[scene,policy].update(counts)
    if totals['all','raw']['removed_present']==0:
        raise ValueError('Original unfiltered teacher cache required')
    with out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=['scene','policy',*totals['all','raw']])
        w.writeheader()
        for (scene,policy), counts in totals.items():
            w.writerow(dict(scene=scene,policy=policy,**counts))
    print('Source classes', [NAMES[c] for c in COMMON])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)
