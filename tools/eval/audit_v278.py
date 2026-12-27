"""Recompute the streaming results and inspect paired scene latency."""
import csv
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import flash_v275 as ref

dev = ref.dev
ROOT = ref.root/'v278'
MODELS = dict(single='v277/m1public',temporal='v277/m1public',clock='v277/m1clock',
              geometry='v277/m1geometry',range='v277/m1range',prior='v270/blind-original-center')
OUTPUT = ref.root/'v278_audit'


def replay():
    meta = json.loads((ROOT/'summary.json').read_text())
    if (meta['smoke'] or dev.digest(ROOT/'timings.csv')!=meta['inputs']['timings.csv']
            or dev.digest(ROOT/'verified.csv')!=meta['inputs']['verified.csv']):
        raise ValueError('Unexpected replay')
    with (ROOT/'timings.csv').open() as handle:
        records = list(csv.DictReader(handle))
    if len(records)!=162*len(MODELS):
        raise ValueError('Frame coverage')
    for j in range(162):
        group = [r for r in records if int(r['frame'])==j]
        if set(r['name'] for r in group)!=set(MODELS) or sorted(int(r['slot']) for r in group)!=list(range(6)):
            raise ValueError('Unpaired order')
    scores,raw,inputs = [],{},{}
    ref_cm,index,_ = dev.a.load(ref.root/'v207')
    shared = ref_cm['public'].sum(-1)
    for arm,folder in MODELS.items():
        select = sorted([r for r in records if r['name']==arm],key=lambda r:int(r['frame']))
        for j,r in enumerate(select):
            if r['scene']!=index['scenes'][j] or r['cold']!=str(j==0 or r['scene']!=index['scenes'][j-1]):
                raise ValueError('Cold boundary mismatch')
        raw[arm] = np.asarray([float(r['ms']) for r in select])
        ref_timing = next(q for q in meta['timing'] if q['variant']==arm)
        for scope in ('all','steady'):
            v = np.asarray([float(r['ms']) for r in select if scope=='all' or r['cold']=='False'])
            m = ref_timing[scope]
            np.testing.assert_allclose([m['mean'],m['per_second'],m['p90']],[v.mean(),1000./v.mean(),np.quantile(v,.9)])
        entries = []
        tag = 'static' if arm=='single' else 'fitted'
        for root in [ROOT/arm,ref.root/folder]:
            data,ids,info = dev.a.load(root)
            if any(not np.array_equal(ids[k],v) for k,v in index.items()):
                raise ValueError('Changed split')
            samples = ref.verify(data,info,tag,shared)
            scores_now = ref.stats(arm,'all',samples.sum(1,dtype=np.int64))[0]
            entries.append(scores_now)
            inputs[str(root)] = dict(report=dev.digest(root/'results.json'),counts=info['counts'])
        row = entries[0]
        row.update({'delta_'+k:row[k]-entries[1][k] for k in ('now','future','two','vru_now','vru_future')})
        scores.append(row)
    contrasts = []
    for arm in MODELS:
        z = raw['prior']-raw[arm]
        for tag,take in dev.splits(index):
            live = np.array([r['cold']=='False' for r in select])&take
            diff = z[live]
            contrasts.append(dict(reference=arm,split=tag,n=len(diff),mean=diff.mean(),median=np.median(diff),
                                  faster=(diff<0.).mean(),q10=np.quantile(diff,.1),q90=np.quantile(diff,.9)))
    OUTPUT.mkdir(parents=True)
    dev.a.write(OUTPUT/'metrics.csv',scores)
    dev.a.write(OUTPUT/'paired_ms.csv',contrasts)
    m = dict(inputs=inputs,source=dev.digest(Path(__file__)),summary=dev.digest(ROOT/'summary.json'),
             output={p.name:dev.digest(p) for p in OUTPUT.iterdir()})
    (OUTPUT/'checks.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print(len(scores),len(contrasts))


if __name__=='__main__':
    replay()
