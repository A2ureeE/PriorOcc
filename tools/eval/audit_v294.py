"""Verify where class-conditioned rays sent RGB mass. Training logs only."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v292 as raw


def summarize(y,arms,key):
    if y.ndim!=3 or y.shape[1:]!=(len(arms),58) or not np.isfinite(y).all() or y.min()<0.:
        raise ValueError('Unexpected depth statistics')
    u = y[:,:,:-1].reshape(len(y),len(arms),19,3).astype('f8')
    np.testing.assert_allclose(u[:,:,:,0],np.broadcast_to(u[:,0:1,:,0],u.shape[:-1]),rtol=.0001,atol=.002)
    np.testing.assert_allclose(u[:,:,:,0].sum(2),u[:,:,:,1].sum(2),rtol=.0002,atol=.002)
    if y[:,0,-1].max()>.01 or (u[:,:,:,2]-u[:,:,:,1]).max()>.003 or u[:,:,17:,2].any():
        raise ValueError('Mass or class mismatch')
    bins = dict(occupied=np.arange(17),free=[17],unknown=[18],vru=[2,6,7])
    bins.update({k:[j] for j,k in enumerate(raw.group.classes.CATEGORIES)})
    rows = []
    for i,k in enumerate(arms):
        v = u[:,i].sum(0)
        total = v[:,0].sum()
        moved = y[:,i,-1].sum(dtype='f8')
        for label,idx in bins.items():
            old,new,own = v[idx].sum(0)
            rows.append(dict(split=key,model=k,category=label,total=total,moved=moved,
                             pct_moved=100.*moved/total,before=old,after=new,assigned=own,
                             pct_before=100.*old/total,pct_after=100.*new/total,
                             purity=100.*own/max(new,1.e-12),assigned_per_original=100.*own/max(old,1.e-12)))
    return rows


def run(root,out):
    data,_ = raw.verify(root,'train')
    rows = []
    for key,keep in raw.group.splits(data):
        if key=='all' or key.startswith('log'):
            rows.extend(summarize(data['ray'][keep],data['arms'],key))
    out.mkdir(parents=True)
    raw.csv.write(out/'allocation.csv',rows)
    for row in rows:
        if row['split']=='all' and row['category']=='occupied':
            print(row['model'],*(round(row[k],4) for k in
                                 ('pct_moved','pct_after','purity','assigned_per_original')))
    paths = [Path(__file__),Path(raw.__file__),root/'record.json',out/'allocation.csv']
    (out/'record.json').write_text(json.dumps({str(k):raw.digest(k) for k in paths},indent=2)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,default=raw.ROOT/'v294/train')
    parser.add_argument('--out',type=Path,default=raw.ROOT/'v294_mass')
    args = parser.parse_args()
    run(args.root,args.out)
