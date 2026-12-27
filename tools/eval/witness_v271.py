"""Scoring only. Separate visible bicyclists, motorcyclists and pedestrians.

Map the official target cells to unambiguous boxes of their own category.
Never use any box to choose a prediction. Displacement truth is stored in
a separate diagnostic file and must not be imported by inference.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import sites_v266 as previous, audit_v211 as report
cache,boxes,require,digest = previous.cache,previous.boxes,previous.require,previous.digest
TYPES = (2,6,7)
OUT = Path('experiment_reports/v271_witness')
WORK = Path('work_dirs/v271_witness')


def category(name):
    if name=='vehicle.bicycle':
        return 2
    if name=='vehicle.motorcycle':
        return 6
    if name.startswith('human.pedestrian.'):
        return 7
    return None


def annotations(pack,data):
    paths = [Path(pack['gt_paths'][i]) for i in data.ids]
    root = paths[0].parents[3]/'v1.0-mini'
    tokens = [p.parent.name for p in paths]
    require(tokens==list(data.geometry['tokens']),'Unexpected sample ids')
    poses,_ = boxes.box_index(root,set(tokens))
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    cls = {v['token']:category(v['name']) for v in read('category')}
    types = {v['token']:cls[v['category_token']] for v in read('instance')}
    attrs = {v['token']:v['name'] for v in read('attribute')}
    selected = {v:{} for v in tokens}
    for b in read('sample_annotation'):
        token = b['sample_token']
        actor = b['instance_token']
        c = types[actor]
        if token not in selected or c is None:
            continue
        flags = [attrs[t] for t in b['attribute_tokens']]
        selected[token][actor] = dict(**b,cls=c,state='|'.join(sorted(flags)) or 'unknown')
    return np.stack([poses[t] for t in tokens]),[selected[t] for t in tokens]


def match(points,items,c):
    """-1 marks no box and -2 marks ambiguity, with no nearest-box fallback."""
    owners = np.full(len(points),-1,np.int32)
    chosen = []
    for key,b in items.items():
        if b['cls']!=c:
            continue
        good = boxes.inside(points,b)
        owners[good] = np.where(owners[good]==-1,len(chosen),-2)
        chosen.append(key)
    return owners,chosen


def sources(data,labels,masks,poses,items):
    packets = []
    counts = []
    for j,i in enumerate(data.ids):
        y,ok = labels[i].numpy(),masks[i].numpy()
        parts = {}
        for cls in TYPES:
            ids = np.flatnonzero(ok.ravel()&(y.ravel()==cls))
            grid = np.stack(np.unravel_index(ids,y.shape),1)
            world = boxes.world_centres(grid,poses[j])
            index,keys = match(world,items[j],cls)
            for k in np.unique(index):
                actor = keys[k] if k>=0 else f'unknown{cls}_{k}'
                parts[actor] = (cls,ids[index==k],world[index==k])
            counts.append(dict(frame=j,scene=data.scenes[j],cls=cls,n=len(ids),
                               unique=int((index>=0).sum()),none=int((index==-1).sum()),
                               overlap=int((index==-2).sum())))
        packets.append(parts)
    return packets,counts


def shifted(target,initial,rotation):
    return ((np.array(target['translation'])-initial['translation'])@rotation)[:2]


def build(data,items,poses,packets):
    rows = []
    points = []
    offset = 0
    for j in sorted(data.anchors):
        for key,(c,ids,_) in packets[j].items():
            if key not in items[j]:
                continue
            start = items[j][key]
            for k in range(1,5):
                if key not in items[j+k]:
                    continue
                end = items[j+k][key]
                require(data.scenes[j]==data.scenes[j+k] and start['cls']==end['cls']==c,'Mismatched track')
                movement = shifted(end,start,poses[j][:3,:3])
                n = len(packets[j+k][key][1]) if key in packets[j+k] else 0
                rows.append(dict(frame=j,scene=data.scenes[j],cls=c,track=key,step=k,kind=end['state'],
                                 dx=movement[0],dy=movement[1],distance=np.linalg.norm(movement),
                                 source=[offset,len(ids)],subsequent=n))
                points.append(ids.astype(np.int32))
                offset += len(ids)
    return rows,np.concatenate(points)


def files():
    paths = [Path(__file__),Path(boxes.__file__),Path(previous.__file__),cache.OUT]
    return {str(p):digest(p) for p in paths}


def read(work=WORK,out=OUT):
    rec = json.loads((out/'checks.json').read_text())
    require(rec['inputs']==files(),'Mismatched VRU cohorts')
    for p in rec['data']:
        require(digest(work/p)==rec['data'][p],'Face of motion table changed')
    rows = defaultdict(list)
    for item in json.loads((work/'rows.json').read_text()):
        rows[item['frame']].append(item)
    return rows,np.load(work/'ids.npy',allow_pickle=False)


def main(args):
    torch.set_num_threads(1)
    require(not args.out.exists() and not args.work.exists(),'Use fresh output')
    data,pack = cache.x.f.labels.open_train()
    y,mask = previous.t.train.score_targets(pack,data.ids)
    poses,items = annotations(pack,data)
    packets,counts = sources(data,y,mask,poses,items)
    rows,points = build(data,items,poses,packets)
    args.work.mkdir(parents=True)
    args.out.mkdir(parents=True)
    report.write(args.out/'support.csv',counts)
    (args.work/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    np.save(args.work/'ids.npy',points)
    summary = []
    for c in TYPES:
        for step in range(1,5):
            actual = [r for r in rows if r['cls']==c and r['step']==step]
            for status in sorted(set(['all']+[r['kind'] for r in actual])):
                use = [r for r in actual if r['kind']==status or status=='all']
                tracks = defaultdict(list)
                for item in use:
                    tracks[item['track']].append(item['distance'])
                avg = np.mean([np.mean(x) for x in tracks.values()])
                summary.append(dict(cls=c,step=step,status=status,tracks=len(tracks),pairs=len(use),
                    sites=sum(r['source'][1] for r in use),future_seen=sum(r['subsequent']>0 for r in use),
                    distance=avg))
    report.write(args.out/'series.csv',summary)
    rec = dict(inputs=files(),data={p.name:digest(p) for p in args.work.iterdir()},
               outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
