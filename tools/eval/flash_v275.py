"""Check the full causal ladder against the single-frame FlashOcc M1 reference.

Reports local paired data only. No external model-zoo numbers are included
in the arithmetic. Raw M1's future rows use a static-world extrapolator.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import classes_v270 as review
dev,classes = review.dev,review.classes
root = Path('experiment_reports')
ARMS = (
    ('public','v207','public'),('clock','v207','lidar'),('floor','v207','lidar_floor'),
    ('clock_gpu','v211_temporal','static'),('clock_readout','v211_temporal','no_image_history'),
    ('clock_temporal','v211_temporal','fitted'),('geometry','v245/base','static'),
    ('geometry_readout','v245/base','no_image_history'),('geometry_temporal','v245/base','fitted'),
    ('legacy_prior','v270/same-original-self','fitted'),('early_prior','v270/same-original-center','fitted'),
    ('range','v270/blind-original-center','static'),('range_legacy','v270/blind-original-self','fitted'),
    ('early_no_history','v270/blind-original-center','no_image_history'),
    ('early_no_update','v270/blind-original-center','no_update'),
    ('combined','v270/blind-original-center','fitted'),('combined_second','v270/blind-original-center1','fitted')
)


def checkpoint(meta):
    if 'checkpoint' in meta:
        return meta['checkpoint']['checkpoint']
    if 'source' in meta:
        return meta['source']
    return meta['provenance']['source']


def verify(table,meta,name,shared):
    chosen = [name] if name in table else [name+'0',name+'1']
    for n in chosen:
        c = table[n]
        np.testing.assert_array_equal(c.sum(-1),shared)
        stats = dev.a.calculate(c.sum(0))
        old = next(meta[key][n] for key in ('scores','results','metrics') if key in meta)
        scores = {k.removeprefix('static_'):v for k,v in old.items()}
        np.testing.assert_allclose([stats[k] for k in ('now','future','two')],
                                   [scores[k] for k in ('now','future_mean','two_seconds')],rtol=0.,atol=1.e-9)
    return np.stack([table[n] for n in chosen])


def official(cm):
    """Replicate per-class union then nanmean over the 17 non-free classes."""
    hits = cm.diagonal(axis1=-2,axis2=-1)[...,:17]
    union = (cm.sum(-2)+cm.sum(-1))[...,:17]-hits
    valid = union>0
    if np.any(valid.sum(-1)==0):
        raise ValueError('No valid classes')
    return (100.*hits/union.clip(min=1)).sum(-1)/valid.sum(-1),valid.sum(-1)


def stats(tag,split,cm):
    iou,n,tp,fp = classes.analyze(cm)
    values,count = official(cm)
    geo = [dev.a.calculate(c) for c in cm]
    vru = iou[:,[2,6,7]].mean(-1)
    total = iou[:,:17].mean(-1)
    row = dict(model=tag,split=split,seeds=len(cm),now=total[0],future=total[1:].mean(),two=total[4],
               nanmean_now=values[:,0].mean(),union_classes=count[:,0].min(),gt_classes=(n[0,:17]>0).sum(),
               vru_now=vru[0],vru_future=vru[1:].mean(),vru_two=vru[4],
               geo_now=np.mean([r['geo_now'] for r in geo]),geo_future=np.mean([r['geo_future'] for r in geo]),
               no_trailer_now=np.delete(iou[0,:17],9).mean(),
               no_trailer_future=np.delete(iou[1:,:17],9,axis=1).mean())
    entries = []
    for j,label in enumerate(classes.CATEGORIES):
        entries.append(dict(model=tag,split=split,category=label,index=j,n=n[0,j],tp=tp[0,j],fp=fp[0,j],
                            fn=n[0,j]-tp[0,j],future_n=n[1:,j].sum(),future_tp=tp[1:,j].sum(),
                            future_fp=fp[1:,j].sum(),now=iou[0,j],future=iou[1:,j].mean(),two=iou[4,j]))
    return row,entries


def main(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    ref,ids,info = dev.a.load(root/'v207')
    source = checkpoint(info)
    denom = ref['public'].sum(-1)
    released = dev.digest(args.release)
    if (dev.digest(args.source)!=source or denom.sum()!=47617421 or released!=source
            or args.release.resolve()==args.source.resolve()):
        raise ValueError('Not the same checkpoint or evaluation population')
    results,per_class,files = [],[],{}
    for tag,folder,mode in ARMS:
        path = root/folder
        table,frames,meta = dev.a.load(path)
        if set(ids)!=set(frames) or any(not np.array_equal(ids[k],frames[k]) for k in ids):
            raise ValueError('Changed frame or anchor identity')
        if source!=checkpoint(meta):
            raise ValueError('Different external weights')
        records = verify(table,meta,mode,denom)
        files[tag] = dict(path=str(path),mode=mode,counts=meta['counts'],report=dev.digest(path/'results.json'))
        for name,mask in dev.splits(frames):
            row,rows = stats(tag,name,records[:,mask].sum(1,dtype=np.int64))
            results.append(row)
            per_class.extend(rows)
            if name=='all':
                print(tag,*[round(float(row[k]),4) for k in ('now','future','two','nanmean_now','geo_now','vru_now')])
    args.out.mkdir(parents=True)
    dev.a.write(args.out/'scores.csv',results)
    dev.a.write(args.out/'classes.csv',per_class)
    src = [Path(__file__),Path(classes.__file__),Path(dev.__file__),Path(dev.a.__file__),Path(review.__file__)]
    release = dict(url='https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view',
                   sha256=released,size=args.release.stat().st_size)
    manifest = dict(source=source,release=release,frames=len(ids['positions']),anchors=int(ids['anchor'].sum()),
                    scored=int(denom.sum()),subjects=files,programs={str(p):dev.digest(p) for p in src},
                    tables={p.name:dev.digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--release',type=Path,default=Path('work_dirs/flash_m1_official_v275.pth'))
    p.add_argument('--out',type=Path,default=root/'v275_flash')
    main(p.parse_args())
