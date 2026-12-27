"""Training-only v207 pooling audit. Use calibrated six-camera data, one frozen image encoder."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as camera, geometry_v212 as g
from tools.eval import measure_metric_v199 as exact

ref, reg, require = g.ref, g.reg, g.require
PAIRS = (('public','lidar'),('public','aligned'),('aligned','lidar'),
         ('lidar','end_mid'),('lidar','cell_edge'),('end_mid','cell'),('cell_edge','cell'),('lidar','cell'))


def render(r):
    frames = []
    for path in r['paths'][:6]:
        with Image.open(path) as im:
            frames.append(camera.render(im,'cubic'))
    return torch.from_numpy(np.stack(frames)).flip(-1)


def save(folder, maps, summary):
    folder.mkdir(parents=True)
    for tag, table in maps.items():
        rows = [dict(split=k[0],mode=k[1],group=k[2],**v) for k,v in sorted(table.items())]
        with (folder/(tag+'.csv')).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')


@torch.inference_mode()
def run(root, checkpoint, reference, out):
    require(not out.exists(),'Use a fresh output directory')
    reg.windows.worker_init(0)
    ds, raw = exact.train(root)
    meta = json.loads((reference/'summary.json').read_text())
    require(meta['train'] == ds.identity and meta['anchors'] == len(ds), 'Changed training anchors')
    model = ref.Reference(checkpoint)
    tables = defaultdict(lambda:defaultdict(Counter))
    err, total = 0., 0
    elapsed = time.perf_counter()
    for i, token in enumerate(ds.tokens):
        scene = ds.scenes[i]
        r = raw.frame(token)
        probs, feat = model.image(render(r))
        # Load only the current training frame labels after the predictor has run.
        gt, visible = ds.targets(i)
        p = g.flatten(probs).numpy()
        require(np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=1.e-6),
                'Invalid probability budget')
        depth = g.sensor_return(r,reg.lidar(r))
        col = g.destinations(gt,visible)
        total += int((depth['cell'] > 0).sum())
        splits = (scene,meta['light'][scene],'total')

        def add(tag, mode, records):
            for group, row in records.items():
                for level in splits:
                    tables[tag][level,mode,group].update(row)
        hits = {}
        for item in g.grids(r):
            mode = item.mode
            points = g.flatten(item.xyz)
            pool = g.partition(points)
            hits[mode] = g.first(item,points,gt,visible)
            sources = g.ray_values(item,points,pool,p,hits[mode],depth)
            target = g.columns(pool,p,col)
            summary = sources['all']
            retained = sum(summary[k] for k in ('strict','below','side','both'))
            require(abs(retained-target['all']['total']) < 1.e-5 and retained <= g.RAYS+.01,
                    'Unbalanced source and destination masses')
            require(summary['low_before'] < .01, 'A below-limit sample precedes a physical first occupied voxel')
            add('source',mode,sources)
            add('destinations',mode,target)
            if mode in ('public','lidar'):
                energy, error = g.feature_norm(item,pool,probs,feat,col)
                add('vectors',mode,energy)
                err = max(err,error)
        require(tuple(hits) == g.MODES,'Invalid geometry schedule')
        for old,new in PAIRS:
            add('pairs',old+'__'+new,g.compare(hits[old],hits[new]))
        if i in (0,5) or (i+1)%25 == 0:
            accum = tables['source']['total','public','all']
            print(i+1,scene,round(time.perf_counter()-elapsed,2),
                  {k:round(100*accum[k]/accum['n'],5) for k in ('strict','below','side','both')},
                  'error',err,flush=True)
    with (reference/'rays.csv').open() as f:
        baseline = next(row for row in csv.DictReader(f) if row['split']=='total' and row['mode']=='bottom')
    require(total == int(baseline['lidar']), 'Changed raw sensor projection')
    for mode in g.MODES:
        src = tables['source']['total',mode,'all']
        require(src['n'] == len(ds)*g.RAYS and
                abs(src['below']+src['both']-src['low_near']-src['low_mid']-src['low_deep']) < 1.e-5,
                'Missing source count or vertical partition')
    paths = (Path(__file__),Path(g.__file__),Path(ref.__file__),Path(camera.__file__),Path(reg.__file__),
             Path(reg.windows.__file__),Path(reg.windows.adapter['__file__']),Path(exact.__file__),
             reference/'rays.csv', reference/'summary.json')
    summary = dict(train=ds.identity, light=meta['light'], anchors=len(ds), signature=model.signature,
                   modes=g.MODES, max_bev_superposition_error=err, sensor_cells=total,
                   sha256={p.name:reg.digest(p) for p in paths})
    save(out,tables,summary)
    print(len(ds),total,err)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=Path('experiment_reports/v199_coverage'))
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.root.resolve(),args.checkpoint,args.reference,args.out)
