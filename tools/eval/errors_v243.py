"""Count-level diagnostics with no access to images, weights or training data."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v211 as a


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(n,mode,split,pair):
    """Average metrics across seeds, never per-frame IoU."""
    score,counts = [],[]
    for cm in pair:
        tp = cm.diagonal(axis1=-1,axis2=-2)
        iou = 100.*tp/(cm.sum(-1)+cm.sum(-2)-tp).clip(min=1)
        row = a.calculate(cm)
        vr = iou[:,[2,6,7]].mean(1)
        row.update(vru_now=vr[0],vru_future=vr[1:].mean(),
                   trailer_now=iou[0,9],trailer_future=iou[1:,9].mean(),
                   cone_now=iou[0,8],manmade_now=iou[0,15],motor_now=iou[0,6])
        score.append(row)
        counts.append(iou)
    stats = dict(path=n,mode=mode,split=split)
    stats.update({k:np.mean([x[k] for x in score]) for k in score[0]})
    cm = np.mean(pair,axis=0)
    iou = np.mean(counts,axis=0)
    details = []
    for k in (0,1):
        # Future error counts are totals over all four horizons.
        x = cm[0] if k==0 else cm[1:].sum(0)
        y = iou[0] if k==0 else iou[1:].mean(0)
        for c in range(17):
            tp = x[c,c]
            fp = x[:,c].sum()-tp
            fn = x[c].sum()-tp
            miss = x[c].copy()
            extra = x[:,c].copy()
            miss[c] = extra[c] = 0.
            details.append(dict(path=n,mode=mode,split=split,steps='future' if k else 'now',category=c,
                         iou=y[c],support=tp+fn,tp=tp,fp=fp,fn=fn,free_as_c=x[17,c],c_as_free=x[c,17],
                         manmade_as_c=extra[15],c_as_truck=miss[10],top_extra=int(extra.argmax()) if fp else -1,
                         count_extra=extra.max(),top_miss=int(miss.argmax()) if fn else -1,count_miss=miss.max()))
    return stats,details


def main(paths,out):
    out.mkdir(parents=True)
    sources,summary,errors = {},[],[]
    root = Path('experiment_reports')
    ref,keys,_ = a.load(root/'v211_temporal')
    support = ref['fitted0'].sum(-1)
    for path in paths:
        group,idx,rec = a.load(root/path)
        for key in keys:
            np.testing.assert_array_equal(idx[key],keys[key])
        sources[path] = digest(root/path/'results.json')
        for name in dict.fromkeys(k.removesuffix('0') for k in group if k.endswith('0') or k=='static'):
            pair = np.stack([group['static']] if name=='static' else [group[name+str(s)] for s in (0,1)])
            np.testing.assert_array_equal(pair[0].sum(-1),support)
            for key in ['all',*sorted(set(idx['scenes']))]:
                good = np.ones(len(pair[0]),bool) if key=='all' else idx['scenes']==key
                row,detail = rows(path,name,key,pair[:,good].sum(1,dtype=np.int64))
                summary.append(row)
                errors.extend(detail)
                if key=='all' and name=='fitted':
                    print(path,*[round(row[m],3) for m in ('now','future','vru_now','vru_future','trailer_now')])
    a.write(out/'summary.csv',summary)
    a.write(out/'errors.csv',errors)
    record = dict(paths=sources,code=digest(Path(__file__)),outputs={p.name:digest(p) for p in out.glob('*.csv')})
    (out/'audit.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('paths',nargs='+')
    args = p.parse_args()
    if len(set(args.paths))!=len(args.paths):
        raise ValueError('Duplicate sources')
    main(args.paths,args.out)
