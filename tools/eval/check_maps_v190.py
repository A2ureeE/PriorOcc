"""Re-encode the first and last complete forecast anchors in each RGB scene.

Checks the auxiliary current surface maps independently of the archived
trajectory labels. Neither ground truth nor past/future predictions enter
this verification.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import record_v190 as record

ar,base,stats = record.ar,record.base,record.stats


@torch.inference_mode()
def run(root,cache):
    out = root/'surface'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    pack,groups,ids,files,entries = base.load_split()
    rows,inputs = [],{}
    for seed in (0,1):
        source = root/'replay'/f'seed_{seed}'
        meta = json.loads((source/'run.json').read_text())
        tags = {int(r['anchor']):r for r in stats.read(source/'frames.csv')}
        if set(tags)!=set(ids) or stats.digest(source/'frames.csv')!=meta['frames']:
            raise ValueError('Incomplete surface cache')
        inputs[str(source/'run.json')] = stats.digest(source/'run.json')
        state,details = record.prior.replay.checkpoint('reflect',seed)
        if details['sha256']!=meta['checkpoint']:
            raise ValueError('Unmatched checkpoint')
        model = ar.core.CameraStudentCore(details['model'],state)
        model.load_state_dict(state,strict=True)
        del state
        model.eval()
        for pair in groups:
            for seq in pair:
                selected = [i for i in seq if int(tags[i]['windows'])==5]
                for i in (selected[0],selected[-1]):
                    path = cache/f'seed_{seed}'/f'{i}.npz'
                    if stats.digest(path)!=tags[i]['archive']:
                        raise ValueError('Changed prediction file')
                    with np.load(path,allow_pickle=False) as f:
                        stored = f['surface']
                    row = base.window(i,entries,files)
                    images = ar.adapter.normalize_views(row['rgb'][None,-1],'cpu')
                    pts = ar.adapter.frustum(row['s2e'][None,-1],row['K'][None,-1],'cpu')
                    raw = model.spatial.forward_frame(model.encoder(images),None,pts)[0][0]
                    labels = raw.float().softmax(-1).half().float().argmax(-1).numpy()
                    surface = record.surface_map(labels)
                    if not np.array_equal(stored,surface):
                        raise ValueError('Cached surface differs from independent re-encoding')
                    rows.append((seed,pack['scenes'][i],i,len(stored),int((surface[:,0]>=0).sum()),
                                 int((surface[:,2]>=0).sum()),int(surface[:,-1].sum())))
                    del raw,row,images,pts
        del model
        base.release_memory()
        print('maps',seed,len(rows),round(monotonic()-tic,1),flush=True)
    if len(rows)!=16 or sum(x[3] for x in rows)!=640000:
        raise ValueError('Missing anchors')
    out.mkdir(parents=True)
    p = out/'checks.csv'
    stats.write(p,('seed','scene','anchor','identical_columns','center_available','ring_available','has_car'),rows)
    inputs[str(Path(__file__))] = stats.digest(Path(__file__))
    info = dict(inputs=inputs,outputs={p.name:stats.digest(p)},seconds=monotonic()-tic,
                checks=len(rows),columns=sum(r[3] for r in rows),threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v190_replay'))
    opts = cli.parse_args()
    record.truth.m.initialize(0)
    torch.set_num_interop_threads(1)
    run(opts.root,opts.cache)
