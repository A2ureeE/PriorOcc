"""All current occupied witnesses, including every missed proposal as standing still."""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v268 as fit, measure_v266 as old
require,digest = fit.require,fit.digest
ROOT = Path('experiment_reports/v268_error')


def upper(source,v,seconds,gt):
    """A diagnostic per track and region. May choose inconsistent links across tracks."""
    out = np.zeros((len(source),2))
    for j in np.unique(source):
        if j<0:
            continue
        choices = np.vstack((np.zeros(2),v['velocity'][v['ids']==j]))
        err = np.linalg.norm(choices*seconds-gt,axis=1)
        out[source==j] = choices[err.argmin()]
    return out


def sample(values,features,src,gt,seconds):
    # Shape [seed, treatment, region, xy], plus an all-zero sentinel for missing cells.
    expanded = np.pad(values,((0,0),(0,0),(0,1),(0,0)))
    base = [np.zeros((len(src),2))]
    results = []
    for view in ('index','extent'):
        owner = features[view].ravel()[src//16]
        base.append(upper(owner,features,seconds,gt))
        results.append(expanded[:,:,owner,:])
    reference = np.broadcast_to(np.stack(base)[None],(len(values),len(base),len(src),2))
    return np.concatenate((reference,*results),1)


def main(args):
    root = args.out/'train'
    require(not root.exists(),'Use a fresh run')
    flows,meta = fit.read(args.trained)
    features,manifest = fit.camera.read()
    scenes,labels = fit.boxes.read('train')
    require(set(features)==set(flows) and set(scenes)<=set(flows),'Mismatched frames')
    names = ['still','oracle_hard','oracle_extent']
    names.extend('_'.join([arm,k,q]) for q in ('hard','extent')
                 for arm in meta['arms'] for k in meta['decisions'])
    entries = defaultdict(list)
    raw = []
    for j,rows in sorted(scenes.items()):
        fold = manifest['stream'][str(j)]['fold']
        require(j in meta['folds'][str(fold)]['valid'],'Predicted the wrong side of the fold')
        values = flows[j].transpose(1,0,2,3,4).reshape(len(meta['seeds']),-1,len(features[j]['kind']),2)
        for item in rows:
            src = fit.boxes.section(item,'source',labels)
            gt = np.array([item['dx'],item['dy']])
            step = item['step']
            v = sample(values,features[j],src,gt,step*.5)
            metrics = old.metrics(v.reshape(-1,len(src),2),gt,.5*step).reshape(len(values),len(names),-1)
            require(np.all(metrics[:,1:3,1]>=-1.e-7),'Static option missing')
            key = (step,item['cls'],item['kind'])
            entries[key].append((item,metrics.mean(0)))
            raw.append(metrics.astype('f'))
    root.mkdir(parents=True)
    rows = old.tables(entries,names)
    old.report.write(root/'results.csv',rows)
    # Store per-seed aggregate views and a per-window error, to permit paired comparisons.
    seed_scores = []
    for s in meta['seeds']:
        by = defaultdict(list)
        at = 0
        for j,items in sorted(scenes.items()):
            for item in items:
                key = (item['step'],item['cls'],item['kind'])
                by[key].append((item,raw[at][s].astype(float)))
                at += 1
        require(at==len(raw),'Wrong grouped sample')
        seed_scores.extend(dict(seed=s,**r) for r in old.tables(by,names) if r['scope']=='track')
    old.report.write(root/'seeds.csv',seed_scores)
    np.savez_compressed(root/'epe.npz',arms=np.asarray(names),epe=np.stack([x[:,:,0] for x in raw]))
    src = [Path(__file__),Path(old.__file__),args.trained/'record.json',fit.camera.OUT,fit.boxes.OUT]
    rec = dict(inputs={str(p):digest(p) for p in src},outputs={p.name:digest(p) for p in root.iterdir()},
               windows=len(raw))
    (root/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--trained',type=Path,default=fit.OUT)
    main(p.parse_args())
