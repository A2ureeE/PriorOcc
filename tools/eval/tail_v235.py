"""Show the actual independent evidence behind each class, including VRUs.

Replay only confusion matrices with identical visible support. Box instances
are counted separately from occupancy and are never input to inference.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v211 as audit

VRU = (2,6,7)
LABELS = ('others','barrier','bicycle','bus','car','construction_vehicle','motorcycle',
          'pedestrian','traffic_cone','trailer','truck','driveable_surface','other_flat',
          'sidewalk','terrain','manmade','vegetation','free')
BOXES = {2:('vehicle.bicycle',),6:('vehicle.motorcycle',),7:('human.pedestrian.adult',
         'human.pedestrian.child','human.pedestrian.construction_worker','human.pedestrian.police_officer'),
         9:('vehicle.trailer',)}
REF = Path('experiment_reports/v211_temporal')
BASE = ('v211_temporal','v223/top2','v229/all_restore','v223/other','v229/row_other',
        'v223/trim_ground','v223/drop','v223/floor')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def counts(cm):
    """Compute IoU from totals, never by averaging per-frame IoU."""
    cm = np.asarray(cm,dtype=np.int64)
    hit = cm.diagonal(axis1=-2,axis2=-1)
    gt = cm.sum(-1)
    pred = cm.sum(-2)
    return dict(iou=100.*hit/(gt+pred-hit).clip(min=1),precision=100.*hit/pred.clip(min=1),
                recall=100.*hit/gt.clip(min=1),gt=gt,hit=hit,missed=gt-hit,fp=pred-hit,
                to_free=cm[...,17],from_free=cm[...,17,:],to_truck=cm[...,10])


def classes(cm,scope,arm,mode):
    # cm indexed by seed, frame, horizon, ground truth and prediction.
    values = counts(cm.sum(1))
    for horizon,ids in [('now',[0]),('future',[1,2,3,4]),('two',[4])]:
        terms = {k:a[:,ids].mean((0,1)) for k,a in values.items()}
        for label in range(17):
            yield dict(arm=arm,mode=mode,scope=scope,horizon=horizon,label=label,name=LABELS[label],
                       **{k:v[label] for k,v in terms.items()})
        yield dict(arm=arm,mode=mode,scope=scope,horizon=horizon,label='vru',name='VRU3',
                   **{k:v[list(VRU)].mean() if k in ('iou','precision','recall') else v[list(VRU)].sum()
                      for k,v in terms.items()})


def inspect(tables,index,arm):
    scopes = {'all':np.ones(162,dtype=bool)}
    for s in sorted(set(index['scenes'])):
        scopes[s] = index['scenes']==s
    scopes['no_0553'] = index['scenes']!='scene-0553'
    for mode in ('static','frozen','fitted','no_image_history'):
        keys = [mode] if mode=='static' else [mode+str(i) for i in range(2)]
        if not all(k in tables for k in keys):
            continue
        cm = np.stack([tables[k] for k in keys])
        for scope,active in scopes.items():
            yield from classes(cm[:,active],scope,arm,mode)


def truth(index,support):
    rows = []
    for c in range(17):
        gt = support[:,0,c]
        rows.append(dict(id=c,label=LABELS[c],frames=int((gt>0).sum()),voxels=int(gt.sum()),
                         scenes=len(set(index['scenes'][gt>0])),future_total=int(support[:,1:,c].sum())))
    return rows


def instances(meta,index):
    read = lambda name:json.loads((meta/(name+'.json')).read_text())
    cat = {q['token']:q['name'] for q in read('category')}
    names = {q['token']:cat[q['category_token']] for q in read('instance')}
    attrs = {q['token']:q['name'] for q in read('attribute')}
    pos = dict(zip(index['tokens'],index['scenes']))
    tracks = defaultdict(list)
    for a in read('sample_annotation'):
        token,track = a['sample_token'],a['instance_token']
        if token not in pos:
            continue
        for k,group in BOXES.items():
            if names[track] in group:
                tracks[pos[token],k,track].append(a)
    rows = []
    for scene in sorted(set(index['scenes'])):
        for k in BOXES:
            ids = [obs for (s,c,_),obs in tracks.items() if s==scene and c==k]
            shifts = [np.linalg.norm(np.ptp(np.asarray([q['translation'] for q in obs])[:,:2],0)) for obs in ids]
            attr = Counter(attrs[t] for obs in ids for q in obs for t in q['attribute_tokens'])
            rows.append(dict(scene=scene,label=k,name=LABELS[k],instances=len(ids),boxes=sum(map(len,ids)),
                             max_range_xy=max(shifts,default=0.),attributes='|'.join(k+'='+str(n) for k,n in sorted(attr.items()))))
    return rows


def paired(x,y,index):
    rows = []
    for mode in ('frozen','fitted','no_image_history'):
        for s in (0,1):
            name = mode+str(s)
            a,b = x[name],y[name]
            for i,scene in enumerate(index['scenes']):
                for k in range(5 if index['anchor'][i] else 1):
                    for cls in (*VRU,9):
                        if not a[i,k,cls].sum():
                            continue
                        aa,bb = a[i,k],b[i,k]
                        rows.append(dict(mode=mode,seed=s,position=i,scene=scene,step=k,cls=cls,
                                         gt=aa[cls].sum(),delta_hit=int(bb[cls,cls])-int(aa[cls,cls]),
                                         delta_free=int(bb[cls,17])-int(aa[cls,17]),
                                         delta_fp=int(bb[:,cls].sum()-bb[cls,cls])-int(aa[:,cls].sum()-aa[cls,cls])))
    return rows


def main(args):
    if args.out.exists():
        raise ValueError('Fresh audit directory required')
    origin,index,_ = audit.load(REF)
    support = origin['static'].sum(-1)
    rows,cache,sources = [],{},{}
    for arm in dict.fromkeys((*BASE,*args.more)):
        path = REF.parent/arm
        tables,align,_ = audit.load(path)
        if set(index)!=set(align) or not all(np.array_equal(index[k],align[k]) for k in index):
            raise ValueError('Wrong anchor identity')
        for values in tables.values():
            np.testing.assert_array_equal(values.sum(-1),support)
        rows.extend(inspect(tables,align,arm))
        sources[arm] = digest(path/'counts.npz')
        if arm in ('v229/all_restore','v223/other'):
            cache[arm] = tables
    boxes = instances(args.meta,index)
    data = dict(classes=rows,support=truth(index,support),boxes=boxes,
                paired=paired(cache['v229/all_restore'],cache['v223/other'],index))
    args.out.mkdir(parents=True)
    for k,items in data.items():
        audit.write(args.out/(k+'.csv'),items)
    meta = dict(program=digest(Path(__file__)),base=digest(Path(audit.__file__)),sources=sources,
                annotations={k:digest(args.meta/(k+'.json')) for k in ('category','instance','attribute','sample_annotation')},
                results={k:digest(args.out/(k+'.csv')) for k in data},vru=VRU,frames=162,windows=138,
                counts='per time and seed, averaged. VRU uses macro IoU, precision and recall; summed counts.')
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for arm in sources:
        val = {(r['label'],r['horizon']):r for r in rows if r['arm']==arm and r['scope']=='all' and r['mode']=='fitted'}
        if val:
            print(arm,*(round(val[k,h]['iou'],3) for k in ('vru',9) for h in ('now','future')))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--meta',type=Path,required=True)
    p.add_argument('--more',nargs='*',default=[])
    main(p.parse_args())
