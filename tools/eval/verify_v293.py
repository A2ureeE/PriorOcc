"""Require exact CPU agreement on all frames before timing sparse updates."""
from argparse import ArgumentParser
from time import perf_counter
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compact_v293 as fast, allocation_v285 as slow, audit_v211 as csv

hist,link,fc = fast.hist,fast.link,fast.fc
require,digest = hist.require,hist.digest
ROOT = Path('experiment_reports/v293_plans')


def compare(track,packed,original,past):
    """Recover the exact list of departures and all incoming contributors."""
    data,n,steps = packed
    route,frac = original
    assert steps==4+int(past) and data.dtype==np.int32
    headers,edges = data[:n],data[n:]
    address,first,remove,last = headers.T
    lookup = route.lookup.numpy().reshape(-1)
    ref = np.flatnonzero(lookup>=0)
    np.testing.assert_array_equal(np.sort(address),ref)
    np.testing.assert_array_equal(lookup[ref],np.arange(n))
    true = np.zeros(n,'f')
    true[route.exits.numpy()] = frac.numpy()[None]
    np.testing.assert_array_equal(remove.view('f'),true[lookup[address]])
    assert len(edges)==len(route.row)
    if len(edges):
        src,value,weight,nxt = edges.T
        np.testing.assert_array_equal(src,track.site[route.row.numpy()])
        np.testing.assert_array_equal(value.view('f'),route.value.numpy())
        np.testing.assert_array_equal(weight.view('f'),frac.numpy()[route.row.numpy()])
        expected = ref[route.dest.numpy()]
        used = np.zeros(len(edges),bool)
        for origin,head,tail in zip(address.tolist(),first.tolist(),last.tolist()):
            prev = -1
            while head>=0:
                assert head>prev and not used[head] and expected[head]==origin
                used[head] = True
                prev,head = head,int(nxt[head])
            assert prev==tail
        assert used.all()
    else:
        assert (first==-1).all() and (last==-1).all()


def inspect_parts(a,b):
    for k,v in vars(a).items():
        if v is None:
            assert getattr(b,k) is None
        else:
            np.testing.assert_array_equal(v,getattr(b,k),err_msg='Different '+k)


def original(history,packet,pose,gaps):
    old,edge = history.prior,history.edge
    flow = history.consume(packet,pose,gaps)
    if flow is not None:
        return hist.track(history.prior,old,history.edge,edge,fc.planar(pose[1]),float(gaps[1]))


def test_frames(name):
    records = hist.cache.read(name)
    stored = hist.read(name)
    table = hist.previous.t.cache.table.open_geometry(name)
    baseline = link.History()
    quick = fast.History()
    pairs = [(original,baseline,slow.prepare),(fast.History.step,quick,fast.prepare)]
    rows = []
    for j,entry in enumerate(records):
        frame = link.reference(hist.cache.load(name,j,records))
        packet = np.ascontiguousarray(frame)
        body,gaps = table['prev2cur'][j],table['gaps'][j]
        runs = {}
        row = dict(name=name,frame=j,token=entry['token'],paired=int(str(j) in stored))
        for i in ([1,0] if j%2 else [0,1]):
            process,state,pack = pairs[i]
            start = perf_counter()
            tracks = process(state,packet,body,gaps)
            mid = perf_counter()
            plans = []
            if tracks is not None:
                for past,tr in enumerate(tracks):
                    plans.append(pack(tr,bool(past)) if i else pack(tr,'split',bool(past)))
            end = perf_counter()
            label = ('ref','new')[i]
            row[label+'_ms'] = (mid-start)*1000.
            row[label+'_routes'] = (end-mid)*1000.
            runs[i] = tracks,plans
        inspect_parts(baseline.prior,quick.prior)
        if baseline.edge is not None:
            for a,b in zip(baseline.edge,quick.edge):
                np.testing.assert_array_equal(a,b)
        row['active'] = len(quick.prior.xy)
        row['actors'] = len(quick.prior.label)
        for key in ('sources','writes','arrivals','new_bytes','old_bytes'):
            row[key] = 0
        require((runs[0][0] is None)==(runs[1][0] is None)==(not row['paired']),'Broken history')
        if row['paired']:
            archive = hist.load(name,j,stored)
            for past,tr in enumerate(archive):
                for i in (0,1):
                    for a,b in zip(tr,runs[i][0][past]):
                        np.testing.assert_array_equal(a,b)
                packed,original_plan = runs[1][1][past],runs[0][1][past]
                compare(tr,packed,original_plan,past)
                row['sources'] += len(tr.site)
                row['writes'] += packed.rows
                row['arrivals'] += len(packed.words)-packed.rows
                row['new_bytes'] += packed.words.nbytes
                row['old_bytes'] += sum(v.numel()*v.element_size() for k,v in vars(original_plan.routes).items()
                                         if k!='shape')+original_plan.fraction.numel()*4
        rows.append(row)
        if j%60==0:
            print(name,j,flush=True)
    return rows


def main(out):
    require(not out.exists(),'New verification only')
    fast.build()
    paths = [Path(m.__file__) for m in (fast,hist,link,slow,fast.pair)]+[fast.SOURCE,Path(__file__)]
    paths += [hist.OUT/(k+'.json') for k in ['train','test']]
    sources = {str(p):digest(p) for p in paths}
    rows = test_frames('train')+test_frames('test')
    linked = [r for r in rows if r['paired']]
    require(len(rows)==404 and len(linked)==384,'Coverage')
    totals = {k:sum(r[k] for r in rows) for k in ('sources','writes','arrivals','active','actors','new_bytes','old_bytes')}
    med = {k:float(np.median([r[k] for r in linked])) for k in ('ref_ms','new_ms','ref_routes','new_routes')}
    require(sources=={str(p):digest(p) for p in paths},'Changed code')
    out.mkdir(parents=True)
    csv.write(out/'timings.csv',[{k:r[k] for k in rows[0]} for r in rows])
    rec = dict(inputs=sources,frames=len(rows),history=len(linked),totals=totals,median=med,
               compiler=fast.FLAGS,table=digest(out/'timings.csv'))
    (out/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(totals,med)


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('--out',type=Path,default=ROOT)
    main(arg.parse_args().out)
