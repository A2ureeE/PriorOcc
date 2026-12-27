"""Compare every light streaming correspondence to the sealed motion trials."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import link_v284 as stream, move_v280 as trial
flow,cache,require,digest = trial.flow,trial.cache,trial.require,trial.digest


def replay(name):
    geometry = trial.t.cache.table.open_geometry(name)
    data,motion = cache.read(name),flow.read(name)
    state = stream.History()
    rows = []
    for j,item in enumerate(data):
        a = cache.load(name,j,data)
        packed = stream.reference(a)
        start = time.perf_counter()
        observed = state.consume(packed,geometry['prev2cur'][j],geometry['gaps'][j])
        end = time.perf_counter()
        plan = stream.ex.prepare(observed) if observed is not None else None
        complete = time.perf_counter()
        if geometry['gaps'][j,1]>0.:
            raw = flow.load(name,j,motion)['raw']
            np.testing.assert_array_equal(raw['owner'],state.prior.owner)
            if observed is None:
                require(np.all(raw['flow'][flow.ARMS.index('continuous')]==0.),'Changed cold start')
            else:
                target = trial.unpack({'raw':raw},'raw','continuous')
                np.testing.assert_array_equal(observed,target)
        rows.append(dict(frame=j,token=item['token'],pair_ms=(end-start)*1000.,
                         route_ms=(complete-end)*1000.,ready=observed is not None,
                         sources=0 if plan is None else len(plan.source),regions=len(state.prior.size)))
    return rows


def main(out):
    require(not out.exists(),'Already checked')
    records = {name:replay(name) for name in ('train','test')}
    sources = [Path(m.__file__) for m in (stream,stream.pair,stream.ex,trial,flow,cache)]+[Path(__file__)]
    sources.extend(path/(name+'.json') for path in (flow.OUT,cache.OUT) for name in records)
    result = dict(source={str(p):digest(p) for p in sources},frames=records)
    for name,rows in records.items():
        live = [x for x in rows if x['ready']]
        print(name,len(rows),len(live),*[np.mean([r[k] for r in live]) for k in
                    ('pair_ms','route_ms','sources','regions')],flush=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v284_motion.json'))
    main(parser.parse_args().out)
