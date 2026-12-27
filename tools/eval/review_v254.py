"""One denominator and explicit families for the retrospective development audit."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v223 as audit
a = audit.a

# Chosen by architectural role. Version order alone does not define a lineage.
OLD = (
    'v96_rows','v97_supervise','v97_prior','v97_both','v106_plain','v106_binary','v106_shared',
    'v131/before','v131/locked','v131/open','v131/teacher',
    'v150/longer','v150/reflect','v160/protect','v166/nopair','v166/mean_nopair','v166/raymean',
    'v172_rgb/acceleration','v187/claim','v187/claim_shared','v187/claim_product',
    'v196/swapped','v196/bottom_rgb','v196/bottom_bgr','v196/center_bgr','v196/cubic_bgr',
    'v218/flat','v218/paired','v218/joint','v218/spatial')
STRONG = (
    'v211_temporal','v223/native','v223/floor','v223/top2','v223/other',
    'v226/paired_0','v226/paired_1','v229/all_restore',
    'v234/semantic_common_0','v234/visual_common_0','v234/position_common_0',
    'v236/inverse8','v236/independent8','v236/peaks8','v237/matched_flat','v237/matched_reverse',
    'v240/full_agree_0','v240/geometry_agree_0','v242/control','v242/roll','v242/uncertainty',
    'v242/pixel','v244/pixel_other','v245/only_prior','v247/prior-only_prior-2',
    'v247/other-only_prior-2','v247/pixel-only_prior-2','v248/uniform','v248/independent',
    'v248/reverse','v249/first-spatial','v249/first-conditional','v249/first-soft')
TABLE = {x for x in STRONG if x.startswith(('v248/','v249/')) or 'pixel' in x or 'other-' in x}
PAIRS = (
    ('v97_both','v97_prior'),('v106_shared','v106_plain'),('v106_binary','v106_plain'),
    ('v131/open','v131/before'),('v131/teacher','v131/open'),('v150/reflect','v150/longer'),
    ('v166/nopair','v150/reflect'),('v187/claim','v150/reflect'),
    ('v196/cubic_bgr','v150/reflect'),('v218/paired','v218/flat'),
    ('v223/top2','v211_temporal'),('v223/other','v223/top2'),('v229/all_restore','v223/top2'),
    ('v226/paired_0','v223/top2'),('v234/semantic_common_0','v234/visual_common_0'),
    ('v236/inverse8','v229/all_restore'),('v237/matched_flat','v236/inverse8'),
    ('v242/control','v242/roll'),('v242/pixel','v242/control'),
    ('v245/only_prior','v229/all_restore'),
    ('v247/prior-only_prior-2','v236/inverse8'),('v247/prior-only_prior-2','v229/all_restore'),
    ('v247/prior-only_prior-2','v245/only_prior'),('v247/pixel-only_prior-2','v247/prior-only_prior-2'),
    ('v247/pixel-only_prior-2','v229/all_restore'),('v247/pixel-only_prior-2','v248/uniform'),
    ('v247/other-only_prior-2','v247/pixel-only_prior-2'),('v249/first-conditional','v249/first-spatial'))


def legacy(folder,idx):
    """Recover exactly fixed_flux, including early archives with other modes."""
    order = {int(s):i for i,s in enumerate(idx['indices'])}
    result = np.zeros((2,162,5,18,18),np.int64)
    seen = set()
    with gzip.open(folder/'counts.csv.gz','rt') as handle:
        for row in csv.DictReader(handle):
            if row['method']!='fixed_flux':
                continue
            j,k,s = order[int(row['anchor'])],int(row['step']),int(row['seed'])
            if ((s,j,k) in seen or idx['scenes'][j]!=row['scene'] or int(row['target'])!=idx['indices'][j+k]
                    or (k and not idx['anchor'][j]) or s not in (0,1) or not 0<=k<=4):
                raise ValueError('History identity mismatch '+str(folder))
            result[s,j,k] = np.array([int(row[f'gt{i}_pred{z}']) for i in range(18) for z in range(18)]).reshape(18,18)
            seen.add((s,j,k))
    if len(seen)!=1428:
        raise ValueError('Incomplete '+str(folder))
    return result


def stats(cm):
    """All 17 categories as usual, plus an auxiliary supported-class macro."""
    values = a.calculate(cm)
    tp = cm.diagonal(axis1=-2,axis2=-1)
    iou = 100.*tp/np.maximum(cm.sum(-1)+cm.sum(-2)-tp,1)
    valid = cm[:,:17,:].sum(2)>0
    support = [float(q[:17][mask].mean()) for q,mask in zip(iou,valid)]
    vru = iou[:,[2,6,7]].mean(1)
    values.update(vru_now=vru[0],vru_future=vru[1:].mean(),truck_now=iou[0,10],
                  trailer_now=iou[0,9],trailer_future=iou[1:,9].mean(),motorcycle_now=iou[0,6],
                  supported_now=support[0],supported_future=np.mean(support[1:]),
                  no_trailer_now=np.delete(iou[0,:17],9).mean(),
                  no_trailer_future=np.delete(iou[1:,:17],9,axis=1).mean())
    return values


def average(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def differences(lookup,scenes,x,y):
    answer = dict(candidate=x,base=y)
    for k in ('now','future','two','geo_now','vru_now','vru_future','ped_now','ped_future',
              'no_trailer_now','no_trailer_future','supported_now','supported_future'):
        def delta(s):
            return lookup[x,s][k]-lookup[y,s][k]
        answer[k] = delta('all')
        if k in ('now','future','vru_now','vru_future','ped_now','supported_now','supported_future'):
            answer[k+'_gains'] = sum(delta(s)>0 for s in scenes)
            answer[k+'_worst'] = min(delta(s) for s in scenes)
            answer[k+'_mean_scene'] = np.mean([delta(s) for s in scenes])
            answer[k+'_omit0553'] = delta('except_scene-0553')
            answer[k+'_min_omit'] = min(delta('except_'+s) for s in scenes)
    return answer


def main(root,out):
    if out.exists():
        raise FileExistsError(out)
    ref,index,rec = a.load(root/'v211_temporal')
    denominator = ref['static'].sum(-1)
    identities,rows,lookup = {},[],{}
    scenes = list(dict.fromkeys(index['scenes']))
    for name in (*OLD,*STRONG):
        folder = root/name
        if name in OLD:
            both = legacy(folder,index)
            archive = folder/'counts.csv.gz'
        else:
            counts,meta,info = a.load(folder)
            for key in index:
                np.testing.assert_array_equal(meta[key],index[key])
            both = np.stack([counts['fitted'+str(s)] for s in (0,1)])
            archive = folder/'counts.npz'
        np.testing.assert_array_equal(both.sum(-1),np.broadcast_to(denominator,both.shape[:-1]))
        identities[name] = audit.digest(archive)
        for split,use in audit.splits(index):
            metrics = [stats(cm[use].astype(np.int64).sum(0)) for cm in both]
            row = dict(path=name,split=split,family='compact' if name in OLD else 'm1',
                       position_average=name in TABLE,**average(metrics),
                       seed_gap=abs(metrics[0]['now']-metrics[1]['now']),
                       seed_gap_future=abs(metrics[0]['future']-metrics[1]['future']))
            lookup[name,split] = row
            rows.append(row)
    contrasts = [differences(lookup,scenes,x,y) for x,y in PAIRS]
    out.mkdir(parents=True)
    a.write(out/'scores.csv',rows)
    a.write(out/'differences.csv',contrasts)
    report = dict(inputs=identities,source=audit.digest(Path(__file__)),reference=audit.digest(Path(a.__file__)),
                  scenes=scenes,current=int(denominator[:,0].sum()),future=int(denominator[:,1:].sum()),
                  count=len(identities),same_truth_support=True,development=True,
                  outputs={p.name:audit.digest(p) for p in out.iterdir()})
    (out/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('complete',len(rows),len(contrasts))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v254_review'))
    args = p.parse_args()
    main(args.root,args.out)
