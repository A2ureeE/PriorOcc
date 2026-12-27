"""Independent aggregate of fixed-weight replay, including label cancellations."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import numpy as np


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def save(path,data):
    with path.open('x') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def main(root,out):
    meta = json.loads((root/'summary.json').read_text())
    if meta['smoke'] or out.exists():
        raise ValueError('Need a full experiment and a fresh output')
    for name,sha in meta['outputs'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Changed '+name)
    trace = rows(root/'trace.csv')
    changes = rows(root/'changes.csv')
    def total(key):
        return sum(float(r[key]) for r in trace)
    def worst(key):
        return max(float(r[key]) for r in trace if r[key])
    if len(trace)!=162 or len({int(r['position']) for r in trace})!=162:
        raise ValueError('Incomplete split')
    checks = {}
    for key in ('paired','reverse','independent'):
        checks[key] = {k:worst(key+'_'+k) for k in ('budget_err','cpu','cpu_pool','forward','spatial')}
        checks[key].update(correlation=total(key+'_cov')/total('total'),
                           positive=total(key+'_correct')/total('rays'),negative=total(key+'_inverted')/total('rays'))
    for key in ('center','normal','stress'):
        checks[key] = {k:total(key+'_'+k)/total('total') for k in ('shift','pooled','quant')}
        checks[key]['above_one_percent_absolute'] = total(key+'_large')/total('rays')
    print('checks',checks)
    rows_out = []
    with np.load(root/'counts.npz',allow_pickle=False) as record:
        cm = record['cm'].astype(np.int64).sum(1)
        names = list(record['modes'])
    for arm in dict.fromkeys(r['arm'] for r in changes):
        data = [r for r in changes if r['arm']==arm]
        if len(data)!=2*(162+4*138):
            raise ValueError('Missing windows')
        acc = np.zeros((2,5,18,18),dtype=np.int64)
        for seed in (0,1):
            acc[seed] = cm[names.index(arm+str(seed))]
            for k in range(5):
                n = sum(int(r['visible']) for r in data if int(r['step'])==k and int(r['seed'])==seed)
                if n!=acc[seed,k].sum():
                    raise ValueError('Unmatched label support')
        tp = acc.diagonal(axis1=-1,axis2=-2)
        iou = tp/np.maximum(acc.sum(-1)+acc.sum(-2)-tp,1)*100.
        miou = iou[:,:,:17].mean((0,2))
        vru = iou[:,:,[2,6,7]].mean((0,2))
        info = dict(arm=arm,now=miou[0],future=miou[1:].mean(),two=miou[4],
                    vru_now=vru[0],vru_future=vru[1:].mean(),trailer=iou[:,0,9].mean(),
                    ped=iou[:,0,7].mean(),posterior_tv=sum(total(arm+str(s)+'_tv') for s in (0,1))/(2*len(trace)))
        for suffix in ('now','future'):
            group = [r for r in data if (int(r['step'])==0)==(suffix=='now')]
            for field in ('visible','changed','fixed','broken','binary','semantic'):
                info[suffix+'_'+field] = sum(int(r[field]) for r in group)/2
            info[suffix+'_rate'] = info[suffix+'_changed']/info[suffix+'_visible']
        rows_out.append(info)
        print(arm,*[round(float(info[k]),6) for k in ('now','future','posterior_tv','now_rate','future_rate')])
    out.mkdir(parents=True)
    save(out/'results.csv',rows_out)
    (out/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports/v252'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v252_audit'))
    args = p.parse_args()
    main(args.root,args.out)
