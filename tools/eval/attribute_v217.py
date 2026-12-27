"""Exact IoU change by distance and source intervention on frozen v217 training predictions."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import analyze_v217 as check

run,require = check.runner,check.require
CLASSES = ('others','barrier','bicycle','bus','car','construction','motorcycle','pedestrian',
           'cone','trailer','truck','driveable','other_flat','sidewalk','terrain','manmade','vegetation')
GROUPS = dict(mIoU=range(17),dynamic8=(2,3,4,5,6,7,9,10),car=(4,),ped=(7,),road=(11,),
              ground=(11,12,13,14),manmade=(15,))
HORIZONS = dict(now=(0,),future=(1,2,3,4),two=(4,))


def pieces(a):
    tp = np.diagonal(a,axis1=-2,axis2=-1)[...,:17]
    gt = a.sum(-1)[...,:17]
    fp = a.sum(-2)[...,:17]-tp
    return tp,gt,fp


def decomposition(before,after):
    """Distribute the actual total IoU change exactly by source of TP and FP changes."""
    a,b = np.asarray(before,np.float64),np.asarray(after,np.float64)
    require(a.shape==b.shape and a.shape[-2:]==(18,18) and a.ndim>=3 and
            (a>=0).all() and (b>=0).all() and np.array_equal(a.sum(-1),b.sum(-1)),
            'Expected paired region confusion matrices with identical labels')
    ta,gt,fa = pieces(a)
    tb,_,fb = pieces(b)
    t0,t1 = ta.sum(-2,keepdims=True),tb.sum(-2,keepdims=True)
    u0,u1 = (gt+fa).sum(-2,keepdims=True),(gt+fb).sum(-2,keepdims=True)
    # A class absent from all GT has zero IoU in both conditions, even for an empty union.
    i0,i1 = t0/np.maximum(1,u0),t1/np.maximum(1,u1)
    tp_term = (tb-ta)*(u0+u1)*50./np.maximum(1,u0*u1)
    fp_term = -(fb-fa)*(t0+t1)*50./np.maximum(1,u0*u1)
    delta = (i1-i0)*100.
    require(np.allclose((tp_term+fp_term).sum(-2,keepdims=True),delta,atol=1.e-10),
            'Non-additive region attribution')
    return tp_term,fp_term,(tb-ta),(fb-fa),gt


def spatial(folder):
    result = []
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        region,scenes,ranges = f['region'],f['region_scenes'],f['ranges']
        modes,full,anchors = f['modes'].tolist(),f['counts'],f['scenes']
    require(len(scenes)==6 and set(scenes)==set(anchors) and
            region.shape==(6,len(modes),5,len(ranges)+1,18,18),'Invalid spatial audit')
    for i,scene in enumerate(scenes):
        require(np.array_equal(region[i].sum(2),full[anchors==scene].sum(0)),'Distance totals changed')
    canonical = region.sum(0)
    for mode in modes[1:]:
        a,b = canonical[0],canonical[modes.index(mode)]
        tt,ff,dt,df,support = decomposition(a,b)
        for horizon,h in HORIZONS.items():
            labels = {**GROUPS,**{'c'+str(k)+'_'+name:(k,) for k,name in enumerate(CLASSES)}}
            for name,idx in labels.items():
                def extract(x):
                    return np.take(np.take(x,h,axis=0),list(idx),axis=-1)
                t,f = [extract(x).mean((0,2)) for x in (tt,ff)]
                nt,nf,n = [extract(x).sum((0,2)) for x in (dt,df,support)]
                for j,low in enumerate([0.,*ranges]):
                    result.append(dict(mode=mode,horizon=horizon,metric=name,min_m=int(low),
                                       max_m=int(ranges[j]) if j<len(ranges) else None,
                                       tp_delta=int(nt[j]),fp_delta=int(nf[j]),gt=int(n[j]),
                                       tp_effect=t[j],fp_effect=f[j],delta=t[j]+f[j]))
    return result


def summaries(folder):
    scores,checks,meta = check.replay(folder)
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        cm,hidden,scenes,modes = f['counts'],f['unseen'],f['scenes'],f['modes']
    ids = np.array([meta['identity']['fold'][s] for s in scenes])
    for log in np.unique(ids):
        per = check.series(cm[ids!=log].sum(0),hidden[ids!=log].sum(0))
        scores['without'+str(log)] = {name:dict(zip(modes,value)) for name,value in per.items()}
    return scores,checks,meta


def merge(reference,source):
    old,original,info = summaries(reference)
    new,replay,meta = summaries(source)
    for key in ('identity','clock','indices','frames','device'):
        require(info[key]==meta[key],'Unmatched '+key)
    discrepancies = {}
    with np.load(reference/'counts.npz',allow_pickle=False) as a,np.load(source/'counts.npz',allow_pickle=False) as b:
        require(np.array_equal(a['tokens'],b['tokens']) and np.array_equal(a['scenes'],b['scenes']),
                'Different anchors')
        u,v = a['counts'],b['counts']
        require(np.array_equal(u[:,0].sum(-1),v[:,0].sum(-1)),'Different GT')
        for key in sorted(set(info['modes']) & set(meta['modes'])):
            x,y = u[:,info['modes'].index(key)],v[:,meta['modes'].index(key)]
            worst = np.abs(check.metrics(x.sum(0))-check.metrics(y.sum(0))).max()
            require(worst<.02,'Unexpected metric shift on '+key)
            discrepancies[key] = dict(max_metric_delta=float(worst),hist_l1=int(np.abs(x-y).sum()))
    for name in new:
        for horizon in new[name]:
            new[name][horizon] = {**old[name][horizon],**new[name][horizon]}
    return new,dict(original_checks=original,source_checks=replay,frames=meta['frames'],
                    repeated=discrepancies,source=check.digest(source/'summary.json'),
                    reference=check.digest(reference/'summary.json'))


def paired(scores):
    rows = []
    cases = list(scores['total']['now'])
    contrasts = [(base,name) for base in ('native','drop','top2') for name in cases if base!=name]
    for base,mode in contrasts:
        for horizon in ('now','future','two','hidden'):
            for split,table in scores.items():
                if split.startswith('scene-'):
                    continue
                difference = table[horizon][mode]-table[horizon][base]
                rows.append(dict(split=split,horizon=horizon,baseline=base,mode=mode,
                                 **dict(zip(check.METRICS,difference))))
    return rows


def components(scores):
    rows = []
    for split,table in scores.items():
        if split.startswith('scene-'):
            continue
        for horizon,values in table.items():
            for key,a,b,base,dest in [('class','trim_ground','trim_other','native','top2'),
                                      ('location','trim_near','trim_far','native','top2'),
                                      ('fix','fix_ground','fix_other','top2','two')]:
                if not {a,b,base,dest} <= set(values):
                    continue
                data = {**values,'drop':values[base],'native':values[dest]}
                first,second,mixed = check.effects(data,a,b)
                for i,metric in enumerate(check.METRICS):
                    rows.append(dict(split=split,horizon=horizon,base=base,dest=dest,axis=key,
                                     metric=metric,first=a,second=b,first_effect=first[i],
                                     second_effect=second[i],interaction=mixed[i],delta=first[i]+second[i]))
    return rows


def source_mass(folder):
    rows = []
    with (folder/'features.csv').open() as f:
        data = list(csv.DictReader(f))
    keys = ('physical','low','ground','other','near','far','positive')
    for mode in sorted({r['mode'] for r in data}):
        group = [r for r in data if r['mode']==mode]
        totals = {k:sum(float(r[k]) for r in group) for k in keys}
        rows.append(dict(mode=mode,frames=len(group),**totals))
    ref = next(row for row in rows if row['mode']=='native')
    for row in rows:
        require(row['frames']==ref['frames'],'Unmatched weights')
        row.update({k+'_pct':100.*row[k]/ref[k] for k in keys if ref[k]>0})
        row['total_pct'] = 100.*(row['physical']+row['low'])/(ref['physical']+ref['low'])
    return rows


def save(reference,source,out):
    require(not out.exists(),'Expected new directory')
    scores,meta = merge(reference,source)
    tables = dict(distance=spatial(source),paired=paired(scores),components=components(scores),
                  mass=source_mass(source))
    out.mkdir(parents=True)
    for key,rows in tables.items():
        if rows:
            run.save(out/(key+'.csv'),rows)
    files = [Path(__file__),Path(check.__file__),*out.glob('*.csv')]
    meta.update(sha256={f.name:check.digest(f) for f in files})
    (out/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(meta['repeated'])
    print([(r['mode'],round(r['mIoU'],3),round(r['ped'],3))
           for r in tables['paired'] if r['baseline']=='native' and r['horizon']=='now'
           and r['split']=='total'])


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    cfg = parser.parse_args()
    save(cfg.reference,cfg.source,cfg.out)
