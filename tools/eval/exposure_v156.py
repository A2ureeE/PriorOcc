"""Check the proposed label allocations using only the real train shards."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v156 as method


def run(out):
    train = method.train
    torch.set_num_threads(1)
    with Path('experiment_reports/v144_sources/exposure.csv').open() as f:
        original = list(csv.DictReader(f))
    meta = json.loads(train.ar.MANIFEST.read_text())
    seen = []
    for rec in meta['shards']:
        if rec['phase']!='train':
            continue
        data = train.ar.open_shard(train.ar.ROOT,rec)
        for row,mask in zip(data['gt'],data['mask']):
            counts = []
            for field,valid in zip(row.numpy(),mask.numpy()):
                counts.append(np.bincount(field[valid],minlength=18)[:18])
            seen.append(counts)
    pop = torch.from_numpy(np.asarray(seen,dtype=np.int64))
    if pop.shape != (206,5,18):
        raise ValueError('Wrong training split')
    k = train.SAMPLES
    selected = method.quotas(pop.view(-1,18),k).view_as(pop)
    if (not torch.equal(selected>0,pop>0) or torch.any(selected>pop)
            or not torch.all(selected.sum(-1)==k)):
        raise ValueError('Invalid class allocation')
    expected = (pop.double()/pop.sum(2,keepdim=True)*k).sum((0,1))*3
    rows = []
    for seed in (0,1):
        active = torch.zeros(18,dtype=torch.long)
        for epoch in range(3):
            for ids in train.batches(list(range(len(pop))),seed,epoch):
                active += (selected[ids].sum(0)>0).sum(0)
        for j in range(18):
            base, = [r for r in original if int(r['seed'])==seed and int(r['class_id'])==j]
            if (abs(float(base['expected_sampled'])-float(expected[j]))>1.e-5
                    or int(base['targets_with_gt'])!=int((pop[:,:,j]>0).sum())):
                raise ValueError('Does not match v144 training census')
            rows.append(dict(seed=seed,label=j,name=base['name'],has_target=int(base['targets_with_gt']),
                             uniform_draws_expected=float(expected[j]),sampled=int(selected[:,:,j].sum()*3),
                             uniform_active_expected=float(base['expected_active_terms']),
                             active=int(active[j]),opportunities=780))
    with out.open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v156_exposure.csv'))
    run(p.parse_args().out)
