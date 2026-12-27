"""Locate all multiply claimed projected vacated cells before pooling track pairs."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_swap_v144 as base
from tools.eval.audit_path_motion import Strata


def overlaps(items):
    claimed = defaultdict(list)
    entered = {}
    for token,c,status,kind,ids in items:
        if status!='moving':
            continue
        if kind=='vacated':
            for v in ids:
                claimed[int(v)].append((token,c,len(ids)))
        if kind=='entered':
            entered[token] = len(ids)
    return [dict(voxel=v,track=t,cls=c,vacated=n,entered=entered.get(t,0))
            for v,q in sorted(claimed.items()) if len(q)>1 for t,c,n in q]


def run(root):
    pack,groups,ids,files,_ = base.load_split()
    strata = Strata(pack,ids,{},{})
    hits = []
    n = 0
    for pair in groups:
        for seq in pair:
            for j,i in enumerate(seq):
                targets = base.load_targets(files,base.targets(seq,j),strata.labels,strata.masks)
                for k,(t,_,_) in enumerate(targets):
                    n += 1
                    if k:
                        hits.extend(dict(scene=pack['scenes'][i],anchor=i,target_frame=t,step=k,**r)
                                    for r in overlaps(strata.subsets(i,t)))
                strata.labels.pop(i)
                strata.masks.pop(i)
            strata.cache.clear()
    baseline = json.loads((root/'reflect_0'/'run.json').read_text())
    if len(hits)!=baseline['collisions'] or n!=714:
        raise ValueError('Partial overlap audit')
    result = dict(rows=hits,frames=n,script=base.digest(Path(__file__)),support_sha256=baseline['support_sha256'])
    print(result)
    with (root/'overlap.json').open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('experiment_reports/v169'))
    if os.getenv('CUDA_VISIBLE_DEVICES')!='-1':
        raise ValueError('CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(ap.parse_args().root)
