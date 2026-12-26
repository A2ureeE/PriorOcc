"""Attribute fixed-17 mIoU changes to misses, free-space errors and class confusions.

Use the symmetric product rule on TP * (1 / union), then split the changes
in TP and FP by whether the other label is free. This is an accounting
identity on pooled counts, not an intervention on individual voxels.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.report_priorocc_joint import score_folder, write, check_seeds

NAMES = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
         'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
         'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation')


def split(a, b):
    """One matrix per method, GT rows and predicted columns. Return IoU points."""
    if (a.shape!=(18,18) or b.shape!=a.shape or np.minimum(a,b).min()<0 or
            not np.array_equal(a.sum(1),b.sum(1))):
        raise ValueError('Need identical class support and nonnegative counts')
    cm = np.stack([a,b]).astype(np.float64)
    tp = cm.diagonal(axis1=1,axis2=2)[:,:17]
    gt = cm[:,:17].sum(2)
    pred = cm[:,:,:17].sum(1)
    union = np.maximum(gt+pred-tp,1.)
    dtp = np.diff(tp,axis=0)[0]
    dfp = pred[1]-pred[0]-dtp
    freed = cm[0,:17,17]-cm[1,:17,17]
    added = cm[1,17,:17]-cm[0,17,:17]
    rate_tp = 100*(1./union).mean(0)
    rate_fp = -100*tp.mean(0)/union.prod(0)
    iou = 100*tp/union
    precision = 100*tp/np.maximum(pred,1.)
    recall = 100*tp/np.maximum(gt,1.)
    terms = dict(fewer_misses=rate_tp*freed, fewer_class_fn=rate_tp*(dtp-freed),
                 fewer_free_fp=rate_fp*added, fewer_class_fp=rate_fp*(dfp-added))
    change = iou[1]-iou[0]
    np.testing.assert_allclose(sum(terms.values()),change,rtol=0,atol=1e-10)
    return dict(base_iou=iou[0],new_iou=iou[1],delta=change,contribution=change/17,
                base_precision=precision[0],new_precision=precision[1],
                base_recall=recall[0],new_recall=recall[1],**terms)


def report(matrices, base, candidate, seeds=(0,1)):
    for task,horizons in [('3d',[0]), ('4d',[1,2,3,4]), ('2s',[4])]:
        values = [split(matrices[(*base,s,h)],matrices[(*candidate,s,h)])
                  for s in check_seeds(seeds) for h in horizons]
        means = {k:np.mean([r[k] for r in values],axis=0) for k in values[0]}
        for i,name in enumerate(NAMES):
            yield dict(base='/'.join(base),candidate='/'.join(candidate),task=task,label=name,
                       **{k:v[i] for k,v in means.items()})
        print('/'.join(candidate),task,'delta',round(means['delta'].mean(),4),
              'without truck',round(np.delete(means['delta'],10).mean(),4))


def main(args):
    reference,matrices = {},{}
    roots = {}
    for path in (args.base,*args.candidates):
        root = path.parent
        if root!=roots.setdefault(root.name,root):
            raise ValueError('Duplicate run name')
    for root in roots.values():
        list(score_folder(root,reference,matrices=matrices,seeds=args.seeds))
    rows = []
    for path in args.candidates:
        rows.extend(report(matrices,args.base.parts[-2:],path.parts[-2:],args.seeds))
    write(args.out,rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path,help='run directory plus /method')
    cli.add_argument('candidates',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--seeds',nargs='+',type=int,default=(0,1))
    main(cli.parse_args())
