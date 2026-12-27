"""Stratified sensitivity to trajectory length. A frame can contain many actors."""
from pathlib import Path
import sys
import json
import hashlib
import csv
import numpy as np


def analyse(path):
    track = json.loads((path/'tracks.json').read_text())
    meta = json.loads((path/'record.json').read_text())
    source = path/'counts.npz'
    if (track['counts'] != meta['outputs']['counts'] or
            hashlib.sha256(source.read_bytes()).hexdigest()!=track['counts'] or any(track['changed'])):
        raise ValueError('Mismatched motion record')
    with np.load(source,allow_pickle=False) as f:
        cm,arms,anchor = f['cm'],list(f['arms']),f['anchors'].astype(bool)
    a,b,c,d = np.asarray(track['duration'],dtype=int).T
    assert (a>=b).all() and (b>=c).all() and np.all((b>0)==(d>=4)) and np.all((c>0)==(d>=6))
    np.testing.assert_array_equal(cm[1:,:,:,0],np.broadcast_to(cm[1,:,:,0],cm[1:,:,:,0].shape))
    for name,ix in [('none_to_three',d<4),('four_to_five',(d>=4)&(d<6)),('six_or_more',d>=6)]:
        use = anchor & ix
        if not use.any():
            continue
        for k,arm in enumerate(arms[1:],1):
            confusion = cm[k][:,use,1:].sum(1,dtype='i8')
            diag = confusion.diagonal(axis1=-2,axis2=-1)
            union = confusion.sum(-1)+confusion.sum(-2)-diag
            iou = diag/union.clip(min=1)*100.
            delta = np.abs(cm[k][:,use,1:].astype('i8')-cm[1][:,use,1:]).sum()//2
            yield dict(split=path.name,longest=name,frames=int(use.sum()),observations=a[use].sum(),
                       min_changed=delta,model=arm,car=iou[:,:,4].mean(),bicycle=iou[:,:,2].mean(),
                       pedestrian=iou[:,:,7].mean(),vru=iou[:,:,[2,6,7]].mean(),
                       car2s=iou[:,3,4].mean(),car_count=confusion[0,:,4].sum(),
                       bicycle_count=confusion[0,:,2].sum(),pedestrian_count=confusion[0,:,7].sum())


if __name__=='__main__':
    root = Path(sys.argv[1])
    rows = [x for name in ('train','test') for x in analyse(root/name)]
    with (root/'length.csv').open('x',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
