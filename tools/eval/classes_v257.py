"""Attribute cross-recording changes to individual classes and support."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import csv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v255 as audit

CATEGORIES = ('other','barrier','bicycle','bus','car','construction_vehicle','motorcycle','pedestrian',
              'traffic_cone','trailer','truck','driveable_surface','other_flat','sidewalk','terrain',
              'manmade','vegetation')


def analyze(cm):
    """[seed,forecast step,true,prediction]. Compute per seed before averaging."""
    tp = np.diagonal(cm,axis1=-2,axis2=-1)
    positive = cm.sum(-1)
    fp = cm.sum(-2)-tp
    if not np.array_equal(positive,np.broadcast_to(positive[0],positive.shape)):
        raise ValueError('Support changed across seeds')
    val = 100.*tp/np.maximum(positive+fp,1)
    return val.mean(0),positive[0],tp.mean(0),fp.mean(0)


def main(args):
    folder = args.audit
    check = json.loads((folder/'checks.json').read_text())
    scores = folder/'scores.csv'
    if scores.parent!=folder or audit.digest(scores)!=check['outputs']['scores.csv'] or args.out.exists():
        raise ValueError('Modified audit or existing destination')
    with scores.open() as stream:
        ref = {(r['model'],r['split']):r for r in csv.DictReader(stream) if r['view']=='history'}
    rows,groups = [],[]
    for name,hashes in check['records'].items():
        paths = [p/name for p in args.roots if (p/name).is_dir()]
        if len(paths)!=1:
            raise ValueError('Missing or duplicate '+name)
        parts,tree,_,proofs = audit.merge(paths[0])
        if {str(i):v for i,v in proofs.items()}!=hashes:
            raise ValueError('Different original counts')
        methods = sorted({k.split('-')[0][:-1] for k in tree})
        for method in methods:
            label = name+'_'+method
            pile = np.stack([tree[method+str(s)+'-history'] for s in range(2)])
            for split,select in audit.splits(parts):
                if not (split=='all' or split.startswith('log')):
                    continue
                cm = pile[:,select].astype(np.int64).sum(1)
                iou,gt,tp,fp = analyze(cm)
                old = ref[label,split]
                np.testing.assert_allclose([iou[0,:17].mean(),iou[1:,:17].mean(),iou[4,:17].mean()],
                                           [float(old[key]) for key in ('now','future','two')],atol=1.e-10)
                for j,c in enumerate(CATEGORIES):
                    rows.append(dict(model=label,split=split,category=c,index=j,n=gt[0,j],tp=tp[0,j],fp=fp[0,j],
                                     fn=gt[0,j]-tp[0,j],future_n=gt[1:,j].sum(),future_tp=tp[1:,j].sum(),
                                     future_fp=fp[1:,j].sum(),now=iou[0,j],future=iou[1:,j].mean(),two=iou[4,j]))
                for key,col in [('all',range(17)),('without_trailer',[j for j in range(17) if j!=9]),
                                ('vru',[2,6,7]),('vehicles',[3,4,5,9,10]),('surfaces',[11,12,13,14])]:
                    groups.append(dict(model=label,split=split,group=key,now=iou[0,col].mean(),
                                       future=iou[1:,col].mean(),two=iou[4,col].mean()))
    args.out.mkdir(parents=True)
    audit.write(args.out/'classes.csv',rows)
    audit.write(args.out/'groups.csv',groups)
    info = dict(audit=audit.digest(folder/'checks.json'),script=audit.digest(Path(__file__)),
                output={p.name:audit.digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(len(rows),'class comparisons verified',flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--roots',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
