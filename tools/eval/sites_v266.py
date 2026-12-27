"""Annotations used ONLY for measuring frozen per-cell motion and forecast errors.

Keep target construction separate from prediction. No identity, position,
mask, displacement or status in this file is an input to the predictor.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict, Counter
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_path_motion as boxes, observations_v266 as cache
require,digest,t = cache.require,cache.digest,cache.x.t
GROUPS = ('source','target','entered','vacated','below','above')
OUT = Path('experiment_reports/v266_sites.json')
WORK = Path('work_dirs/v266_sites')


def witnesses(loc,y,visible):
    """Closest lower visible substrate in each vacated column and a body voxel.

    Count at most one pair per column. The lowest vacated height is the
    body witness. Never count a ground witness above that height.
    """
    empty = np.array([],np.int32)
    if not len(loc):
        return empty,empty
    columns,ids = np.unique(loc//16,return_index=True)
    body = loc[ids]
    h = np.arange(16)[None]
    gt = y.reshape(-1,16)[columns]
    valid = visible.reshape(-1,16)[columns] & (h<(body%16)[:,None]) & (gt>=11) & (gt<=14)
    level = np.where(valid,h,-1).max(1)
    use = level>=0
    return columns[use]*16+level[use],body[use]


def collect(data,pack):
    y,mask = t.train.score_targets(pack,data.ids)
    evaluation = boxes.Strata(pack,data.ids,y,mask)
    rows,cols = [],defaultdict(list)
    offset = Counter()
    for j in sorted(data.anchors):
        initial = data.ids[j]
        for k in range(1,5):
            final = data.ids[j+k]
            require(data.scenes[j]==data.scenes[j+k],'Cross-scene window')
            seen = evaluation.tracks(initial)
            entry = defaultdict(dict)
            for track,cls,kind,key,loc in evaluation.subsets(initial,final):
                entry[(track,cls,kind)][key] = loc
            for (track,cls,kind),part in sorted(entry.items()):
                if track not in seen or track not in evaluation.box[initial]:
                    continue
                c0 = np.array(evaluation.box[initial][track]['translation'])
                c1 = np.array(evaluation.box[final][track]['translation'])
                shift = ((c1-c0)@evaluation.pose[initial][:3,:3])[:2]
                info = dict(frame=int(j),scene=str(data.scenes[j]),step=k,track=track,
                            cls=int(cls),kind=kind,dx=shift[0],dy=shift[1])
                part['source'] = seen[track][0]
                vacated = np.unique(part.get('vacated',np.array([],np.int32)))
                part['below'],part['above'] = witnesses(vacated,y[final].numpy(),mask[final].numpy())
                for key in GROUPS:
                    v = np.unique(np.asarray(part.get(key,[]),np.int32))
                    info[key] = [offset[key],len(v)]
                    offset[key] += len(v)
                    cols[key].append(v)
                rows.append(info)
        if j%50==0:
            print(data.name,j,flush=True)
    return rows,{key:np.concatenate(values) for key,values in cols.items()}


def summary(rows,columns):
    out = {}
    for step in range(1,5):
        for c,s in sorted(set((v['cls'],v['kind']) for v in rows)):
            group = [r for r in rows if r['cls']==c and r['kind']==s and r['step']==step]
            joint = [v for v in group if v['entered'][1] and v['vacated'][1]]
            out[f'{step}_{c}_{s}'] = dict(windows=len(group),tracks=len(set(v['track'] for v in group)),
                joint=len(joint),pairs=len(set(v['track'] for v in joint)),
                witnesses=len(set(v['track'] for v in joint if v['below'][1])),
                positions={key:sum(v[key][1] for v in group) for key in columns})
    return out


def section(row,key,cols):
    start,n = row[key]
    return cols[key][start:start+n]


def paths():
    return {str(v):digest(v) for v in [Path(__file__),Path(boxes.__file__),cache.OUT,Path(t.__file__)]}


def read(name,work=WORK,out=OUT):
    report = json.loads(out.read_text())
    require(paths()==report['inputs'],'Wrong site definitions')
    table = work/(name+'.json')
    points = work/(name+'.npz')
    meta = report[name]
    require(meta['table']==digest(table) and meta['points']==digest(points),'Corrupt evidence')
    entries = defaultdict(list)
    for row in json.loads(table.read_text()):
        entries[row['frame']].append(row)
    with np.load(points,allow_pickle=False) as data:
        return entries,dict(data)


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Use new output')
    args.work.mkdir(parents=True)
    report = dict(inputs=paths())
    train,pack = cache.x.f.labels.open_train()
    for name in ('train','test'):
        data = train if name=='train' else t.split_data(name,pack)
        rows,cols = collect(data,pack)
        table = args.work/(name+'.json')
        points = args.work/(name+'.npz')
        table.write_text(json.dumps(rows,allow_nan=False))
        np.savez_compressed(points,**cols)
        report[name] = dict(table=digest(table),points=digest(points),
                            groups=summary(rows,cols),windows=len(data.anchors))
        print(name,len(rows),report[name]['groups']['1_4_moving'],flush=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
