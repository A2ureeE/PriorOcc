"""Post-hoc effects of perfect corrections at annotated moving cars and people.

Labels and tracks define regions only AFTER replay. No weights, thresholds or
inputs are adapted. Results are specific to the restricted interventions and
do not bound improvements elsewhere. Never report oracle scores as predictions.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_path_motion as motion

tr = motion.tr


def unique_regions(subsets):
    """Deduplicate first within class, then across classes in each region."""
    by_key = defaultdict(list)
    for _, c, status, region, ix in subsets:
        if status == 'moving':
            by_key[c,region].append(ix)
    merged = {}
    for name in ('target','entered','vacated'):
        parts = [v for (c,r), seq in by_key.items() if r==name for v in seq]
        merged[name] = np.unique(np.concatenate(parts)) if parts else np.empty(0,dtype=np.int64)
    if len(np.intersect1d(merged['target'],merged['vacated'])):
        raise ValueError('A cell cannot be visible occupied and visible free')
    if len(np.setdiff1d(merged['entered'],merged['target'])):
        raise ValueError('Entry outside the moving target')
    return merged


def correction(gt, pred, idx):
    """Change only these cells to their actual label, in GT x predicted order."""
    a,b = gt[idx].astype(np.int64),pred[idx]
    if not np.isin(a,[4,7,17]).all():
        raise ValueError('Inconsistent motion labels')
    changes = np.bincount(a*19,minlength=324)-np.bincount(a*18+b,minlength=324)
    return changes.reshape(18,18)


def measures(gt, pred, baseline, region):
    i, j, z = (region[key] for key in ('target','entered','vacated'))
    return dict(target=len(i),entered=len(j),vacated=len(z),
                entered_as_free=int((pred[j]==17).sum()),
                entered_other=int(((pred[j]!=17)&(pred[j]!=gt[j])).sum()),
                stale=int((pred[z]!=17).sum()),
                stale_already_in_current=int(((pred[z]!=17)&(baseline[z]!=17)).sum()),
                stale_added=int(((pred[z]!=17)&(baseline[z]==17)).sum()),
                stale_removed=int(((pred[z]==17)&(baseline[z]!=17)).sum()))


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    pack,_,ids,labels,masks = tr.bench.load_mini(args.cache,5)
    scenes,anchors = tr.fc.chronology(pack,ids)
    strata = motion.Strata(pack,ids,labels,masks)
    if len(anchors)!=138:
        raise ValueError('Protocol mismatch')
    with (args.paths/'metrics.csv').open() as f:
        raw = {(int(r['seed']),r['method'],int(2*float(r['seconds']))):r for r in csv.DictReader(f)
               if r['scene']=='all' and float(r['seconds'])>0}
    rows = []
    for ckpt in args.checkpoints:
        tr.bench.verify_fold(ckpt,5)
        seed = int(ckpt.stem.rsplit('_',1)[1])
        meta = json.loads((args.paths/(ckpt.stem+'.json')).read_text())
        if 'current' not in meta['routes'] or meta['model'] not in tr.bench.STUDENT_VARIANTS:
            raise ValueError('Need the matched current control on single-frame students')
        maps = defaultdict(lambda:np.zeros((18,18),dtype=np.int64))
        counts = defaultdict(lambda:defaultdict(int))
        for j,outputs in motion.replay(ckpt,args,pack,ids):
            if j not in anchors:
                continue
            for k in range(1,5):
                a,t = ids[j],ids[j+k]
                gt = labels[t].numpy().ravel()
                valid = masks[t].numpy().ravel() & (gt<18)
                code = gt[valid].astype(np.int64)*18
                regions = unique_regions(strata.subsets(a,t))
                if not all(valid[ix].all() for ix in regions.values()):
                    raise ValueError('Region outside visibility')
                prior = outputs['current'][k].ravel()
                for method,out in outputs.items():
                    p = out[k].ravel()
                    key = method,k
                    counts[key]['anchors'] += 1
                    for name,value in measures(gt,p,prior,regions).items():
                        counts[key][name] += value
                    maps[key,'base'] += np.bincount(code+p[valid],minlength=324).reshape(18,18)
                    for name,ix in regions.items():
                        maps[key,name] += correction(gt,p,ix)
                    e = regions['entered']
                    maps[key,'missed'] += correction(gt,p,e[p[e]==17])
        for key,stats in counts.items():
            name,k = key
            base = maps[key,'base']
            original = tr.fc.metrics(base)['miou17']
            ref = raw[seed,name,k]
            if (stats['anchors']!=138 or ref['checkpoint_sha256']!=meta['sha256'] or
                    abs(original-float(ref['miou17']))>.001):
                raise ValueError('Replay mismatch')
            gains = {}
            for what in ('vacated','missed','entered','target','target+vacated'):
                updated = base+sum(maps[key,s] for s in what.split('+'))
                if (updated<0).any() or not np.array_equal(updated.sum(1),base.sum(1)):
                    raise ValueError('Inconsistent edited counts')
                gains[what+'_gain_pp'] = tr.fc.metrics(updated)['miou17']-original
            rows.append(dict(seed=seed,method=name,step=k,checkpoint_sha256=meta['sha256'],
                             **stats,actual_miou=original,**gains))
        print('Verified',ckpt.name,flush=True)
    with args.out.open('x',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path,nargs='+')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.set_defaults(reference=None)
    run(p.parse_args())
