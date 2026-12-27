"""Evaluate sensor-frame predictions separately, without any occupancy labels."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import hashlib
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import coordinate_v328 as method

digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def predict(geometry):
    scenes = geometry['scenes']
    observations = {}
    for i,(d,g) in enumerate(zip(geometry['prev2cur'],geometry['gaps'])):
        if g[0]>0.:
            assert i>=2 and scenes[i-2]==scenes[i]
            observations[i] = {k:method.extrapolate(d,g,k) for k in method.MODES}
    return observations


def errors(geometry,predictions,split):
    scenes = geometry['scenes']
    rows = []
    for i,estimates in predictions.items():
        if i+4>=len(scenes) or scenes[i]!=scenes[i+4]:
            continue
        true = np.eye(3)
        for k in range(1,5):
            true = method.ego.fc.planar(geometry['prev2cur'][i+k,1])@true
            for key,transforms in estimates.items():
                predicted = transforms[k]
                delta = predicted-true
                shift = np.linalg.norm(delta[:2,2])
                heading = predicted[:2,:2]@true[:2,:2].T
                turn = abs(np.arctan2(heading[1,0],heading[0,0]))
                ring = np.hypot(shift,40.*np.sin(turn/2))
                rows.append(dict(split=split,scene=str(scenes[i]),frame=i,step=k,model=key,
                                 ring=ring,displacement=shift,degrees=turn*180./np.pi,
                                 robust=ring/(ring+method.CELL)))
    assert len(rows)=={'train':206,'test':138}[split]*4*len(method.MODES)
    return rows


def summary(rows):
    fields = ('ring','displacement','degrees','robust')
    for split in ('train','test'):
        part = [row for row in rows if row['split']==split]
        for name in ['all',*sorted(set(row['scene'] for row in part))]:
            selected = [r for r in part if name in ('all',r['scene'])]
            for k in range(5):
                for arm in method.MODES:
                    match = [r for r in selected if (k==0 or k==r['step']) and r['model']==arm]
                    yield dict(split=split,scene=name,step=k,model=arm,samples=len(match),
                               **{key:float(np.mean([r[key] for r in match])) for key in fields})


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('work_dirs/v211_trunk_fp32'))
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frames = []
    sources = {str(Path(a).resolve().relative_to(Path.cwd())):digest(Path(a)) for a in
               [__file__,method.__file__,method.ego.__file__,method.legacy.__file__]}
    for name in ('train','test'):
        path = args.root/(name+'_geometry.npz')
        assert digest(path)==json.loads((args.root/'geometry.json').read_text())['files'][name]
        sources[path.name] = digest(path)
        with np.load(path,allow_pickle=False) as f:
            geom = dict(f)
        proposals = predict(geom)
        frames.extend(errors(geom,proposals,name))
    args.out.mkdir(parents=True)
    for tag,rows in [('frames',frames),('summary',list(summary(frames)))]:
        with (args.out/(tag+'.csv')).open('x',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    report = dict(inputs=sources,outputs={f.name:digest(f) for f in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(report,indent=2)+'\n')
