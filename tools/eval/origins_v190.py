"""Post-hoc check of what each forecast origin actually saw at a matched event.

The same road point need not be covered by the departing car two seconds
earlier. Use exact annotated poses only to stratify targets, never as inputs.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import backproject_v190 as back

g,score,stats = back.g,back.score,back.stats


def category(mapped,truth,mask,same_car):
    old = mapped.clip(min=0)
    y = truth[old]
    seen = mask[old]&(y<18)
    label = np.full(len(mapped),'other',dtype='<U12')
    label[(y>=11)&(y<=14)] = 'ground'
    label[y==17] = 'air'
    label[y==4] = 'car'
    label[np.isin(old,same_car)] = 'track'
    label[~seen] = 'hidden'
    label[mapped<0] = 'outside'
    return label


def run(root,work):
    out = root/'origins'
    if out.exists():
        raise FileExistsError(out)
    records,x = score.sites(root,work/'v190_sites','dev')
    _,_,anchors,e,_ = g.load('dev')
    body = score.body_indices(records,x,e)
    events = Counter()
    for r in records:
        if not (r['common_target'] and r['supported_ground']):
            continue
        q = score.selection(r)
        ix = np.flatnonzero(x['visible'][q]&x['support'][q])+q.start
        t = r['target_frame']
        for lag in range(1,5):
            u = t-lag
            if u not in anchors:
                raise ValueError('Invalid origin')
            same = e.tracks(u).get(r['track'],(np.empty(0,np.int64),))[0]
            def old_labels(ids):
                mapped = back.project(ids,e.pose[u],e.pose[t])
                return category(mapped,e.labels[u].numpy().ravel(),e.masks[u].numpy().ravel(),same)
            floor,car = old_labels(x['ground'][ix]),old_labels(body[ix])
            events.update((r['kind'],lag*.5,r['scene'],f,c) for f,c in zip(floor,car))
    summary = Counter()
    for (kind,lag,scene,low,high),n in events.items():
        summary[kind,lag,'all',low,high] += n
    for r in stats.read(root/'summary'/'support.csv'):
        if r['phase']=='dev' and r['origin']=='same_target':
            for h in (.5,1.,1.5,2.):
                n = sum(v for k,v in summary.items() if k[:2]==(r['kind'],h))
                if n!=int(r['supported_ground']):
                    raise ValueError('Unexpected matched event support')
    out.mkdir(parents=True)
    path = out/'earlier.csv'
    stats.write(path,('kind','lead','scope','earlier_ground','earlier_body','columns'),
                ((*key,n) for key,n in sorted((events+summary).items())))
    inputs = [__file__,back.__file__,score.__file__,root/'dev'/'run.json',root/'summary'/'support.csv']
    info = dict(inputs={str(p):stats.digest(Path(p)) for p in inputs},
                outputs={path.name:stats.digest(path)},threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('checked',sum(summary.values()),'matched previous states')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--workspace',type=Path,default=Path('work_dirs'))
    opts = cli.parse_args()
    g.m.initialize(0)
    torch.set_num_interop_threads(1)
    run(opts.root,opts.workspace)
