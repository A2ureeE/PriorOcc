"""Six-epoch matched camera augmentation, held-out by scene before all local fits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import outer_camera_v147 as outer, protocol_v150 as views

train = outer.train
ARMS = dict(longer=6,reflect=6)
PLAN = Path('doc/priorocc_v164_plan.md')
SOURCES = (__file__,views.__file__,train.ar.adapter.__file__,PLAN)


def exposure(data, visits, mode, seed):
    tokens = [data.rows[i]['token'] for i in data.ids]
    if (mode not in ARMS or not tokens or len(set(tokens))!=len(tokens)
            or visits!={t:6 for t in tokens}):
        raise ValueError('Every fitting window must have exactly six visits')
    count = len(tokens)*6
    if mode=='reflect':
        if any(sum(views.orientation(t,c,seed,i) for i in range(6))!=3
               for t in tokens for c in range(6)):
            raise ValueError('Unbalanced encoding views')
    return dict(views=count*6,flipped=count*3 if mode=='reflect' else 0,visits=count)


def order_sha(ids,seed):
    order = [train.batches(ids,seed,k) for k in range(6)]
    return sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest()


def fit_one(mode,seed,origin,data,meta,path,resume):
    if views.ARMS!=ARMS or mode not in ARMS or train.BATCH!=4:
        raise ValueError('Unexpected camera comparison or batch')
    meta.update(epochs=6,order_sha256=order_sha(data.ids,seed),
                initial_lr=dict(encoder=1.e-5,spatial=1.e-4,readout=3.e-3))
    if resume and path.exists():
        saved = json.loads(path.with_suffix('.json').read_text())
        if (saved['identity']!=meta or saved['sha256']!=outer.digest(path)
                or len(saved['training'])!=ARMS[mode]):
            raise ValueError('Unmatched saved fold or recipe')
        return saved
    random.seed(seed)
    np.random.seed(seed)
    def build(variant):
        return views.Student(variant,train.ar.BACKBONE,samples=train.SAMPLES)
    core = train.ready('open',seed,origin,data,build=build)
    core.configure(mode,seed)
    curve,state = train.fit(mode,seed,core,data,ARMS[mode],expected_windows=len(data.ids))
    del state
    audit = exposure(data,core.visits,mode,seed)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        torch.save(core.state_dict(),f)
    rec = dict(identity=meta,training=curve,sha256=outer.digest(path),exposure=audit)
    outer.write(path.with_suffix('.json'),rec)
    return rec


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v164'))
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v164_finetune'))
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--check',action='store_true')
    outer.run(ap.parse_args(),recipe=sys.modules[__name__])
