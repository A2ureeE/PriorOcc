"""Separate extra VRU false alarms by true source after all predictions have been frozen."""
from pathlib import Path
import numpy as np
import json
import hashlib
import csv
import sys

LABELS = ('other','barrier','bicycle','bus','car','construction_vehicle','motorcycle',
          'pedestrian','traffic_cone','trailer','truck','drivable_surface','other_flat',
          'sidewalk','terrain','manmade','vegetation','free')


def collect(root,name,left,right):
    rec = json.loads((root/name/'record.json').read_text())
    path = root/name/'counts.npz'
    if (rec['smoke'] or hashlib.sha256(path.read_bytes()).hexdigest()!=rec['outputs']['counts']):
        raise ValueError('Expected a verified full archive')
    with np.load(path,allow_pickle=False) as f:
        i,j = (list(f['arms']).index(v) for v in (left,right))
        a,b = f['cm'][[i,j]].mean(1).sum(1)
    np.testing.assert_array_equal(a.sum(-1),b.sum(-1))
    for h,keep in [('now',slice(0,1)),('future',slice(1,5))]:
        x,y = (v[keep].sum(0) for v in (a,b))
        for c in (2,6,7):
            for k,label in enumerate(LABELS):
                yield dict(split=name,time=h,predicted=LABELS[c],actual=label,
                           trial=x[k,c],control=y[k,c],delta=x[k,c]-y[k,c])


if __name__=='__main__':
    root,out,left,right = sys.argv[1:]
    rows = [r for name in ('train','test') for r in collect(Path(root),name,left,right)]
    p = Path(out)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
