"""Summarize matched camera-visible regions. Never average mIoU across regions."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import math

REGIONS = ('all','0-20','20-40','40+')
METRICS = ('miou17','geo','precision','recall','ped','car','truck','dynamic8','iou_2','iou_6','iou_8','road','walk')


def read(paths, seeds=(0,1)):
    data, support, hashes = defaultdict(dict), {}, {}
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                variant, probe = row['variant'], row['probe']
                key = int(row['seed']), row['region'], int(row['step'])
                seed, region, step = key
                if key in data[variant,probe] or int(row['anchors'])!=(138 if step else 162):
                    raise ValueError('Duplicate or wrong number of anchors')
                if len(row['sha256'])!=64 or hashes.setdefault((variant,seed),row['sha256'])!=row['sha256']:
                    raise ValueError('Different weights in matched readout')
                gt = tuple(int(row[f'gt_{c}']) for c in range(18))
                if min(gt)<0 or support.setdefault((region,step),gt)!=gt:
                    raise ValueError('Camera-visible label counts must match')
                scores = {m:float(row[m]) for m in METRICS}
                if not all(math.isfinite(v) for v in scores.values()):
                    raise ValueError('Invalid metric')
                data[variant,probe][key] = scores
    grid = {(seed,r,k) for seed in seeds for r in REGIONS for k in range(5)}
    if not data or any(set(rows)!=grid or (tag,'clean') not in data for (tag,_),rows in data.items()):
        raise ValueError('Require full paired seed, horizon, probe and range coverage')
    for step in range(5):
        for c, n in enumerate(support['all',step]):
            if sum(support[r,step][c] for r in REGIONS[1:])!=n:
                raise ValueError('Regional GT counts do not add up')
    return data, support


def summarize(data, support, base, seeds=(0,1)):
    for (variant,probe),scores in data.items():
        for region in REGIONS:
            for label, times in [('current',[0]),('future',range(1,5))]:
                keys = [(s,region,k) for s in seeds for k in times]
                row = dict(variant=variant,probe=probe,region=region,task=label,reference=base,
                           gt_ped_per_step=mean(support[region,t][7] for t in times),
                           gt_car_per_step=mean(support[region,t][4] for t in times))
                for metric in METRICS:
                    row[metric] = mean(scores[k][metric] for k in keys)
                    for name,ref in [('vs_base',base),('vs_clean',variant)]:
                        row[f'{metric}_{name}'] = mean(scores[k][metric]-data[ref,'clean'][k][metric] for k in keys)
                yield row


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths',type=Path,nargs='+')
    ap.add_argument('--base',default='Real_v90_early')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    result = list(summarize(*read(args.paths),args.base))
    with args.out.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(result)
    print('rows',len(result))
