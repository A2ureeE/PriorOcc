"""Single-thread cubic_bgr reference replay and v210 geometry actions."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as camera
from tools.eval import train_causal_camera as driver
from tools.eval import train_v196 as training
from tools.eval import summarize_v169 as stats
from tools.eval import transport_v210 as motion

ar = camera.ar
MODE = 'cubic_bgr'
REFERENCE = training.ROOT/MODE
SOURCE = training.WORK/MODE


def windows():
    pack = torch.load(ar.BASE,map_location='cpu',weights_only=True,mmap=True)
    data = camera.Windows(pack,'test',MODE)
    training.check_inputs(data,pack,'test',MODE,data.input_sha)
    if (not data.reverse or data.grid!='cubic' or len(data.ids)!=162 or
        len(data.anchors)!=138 or data.depth or data.foreground is not None):
        raise ValueError('Unrecognized stream, training source or scene coverage')
    return pack,data


def restore(seed):
    path = SOURCE/f'student_{seed}.pt'
    meta = json.loads(path.with_suffix('.json').read_text())
    archived = REFERENCE/f"{meta['model']}_{seed}.json"
    reference = json.loads(archived.read_text())
    if (meta['seed']!=seed or meta['mode']!=MODE or meta['ego']!='acceleration'
        or meta['details']['raster_driver']!=stats.digest(Path(training.__file__))
        or meta['sha256']!=reference['sha256'] or meta['details']!=reference['details']):
        raise ValueError('Wrong raster student')
    model = driver.restore(path,meta)
    if model.training or model.projector is not None or model.weights.device.type!='cpu':
        raise ValueError('Expected teacher-free CPU inference')
    return model,meta,tuple(map(Path,(path,path.with_suffix('.json'),archived)))


def controls(data,seed):
    records = {}
    for r in stats.read(REFERENCE/'counts.csv.gz'):
        if int(r['seed'])!=seed:
            continue
        i,k = int(r['anchor']),int(r['step'])
        key = r['scene'],i,k
        j = data.ids.index(i)
        if (key in records or r['method']!='fixed_flux' or int(r['target'])!=i+k
            or data.scenes[j]!=r['scene'] or k not in range(5) or (k and j not in data.anchors)):
            raise ValueError('Misaligned original confusion')
        records[key] = np.array([int(r[f]) for f in stats.CM]).reshape(18,18)
    if Counter(k for _,_,k in records)!=stats.COVERAGE:
        raise ValueError('Original coverage changed')
    return records


def window(data,j):
    i = data.ids[j]
    batch = data.batch([i])
    if (set(batch)!=ar.adapter.INPUT_KEYS or batch['token']!=[data.rows[i]['token']]
        or not torch.equal(batch['rgb'][0],data.rows[i]['rgb'].flip(-1))):
        raise ValueError('Wrong color order or extra fields')
    active = j>0 and data.scenes[j]==data.scenes[j-1]
    if active:
        last = data.rows[data.ids[j-1]]
        if not all(torch.equal(batch[q][0,0],last[q][1]) for q in ('K','s2e')):
            raise ValueError('Past camera changed')
        if not torch.equal(batch['rgb'][0,0],last['rgb'][1].flip(-1)):
            raise ValueError('Past BGR stream changed')
    if bool(batch['image_valid'][0,0])!=active:
        raise ValueError('Invalid reset')
    return batch


def infer(model,batch):
    """Only the current raster is encoded. Previously encoded images never change."""
    inputs = ar.adapter.prepare_inputs(batch,'cpu',training=False)
    now = model._frame(inputs.current,False)[0][0].float().softmax(-1).contiguous()
    transforms,gaps = inputs.prev2cur[0],inputs.gaps[0]
    odom = (ar.fp.ego_motion.extrapolate(transforms,gaps,'acceleration') if gaps[0]>0 else transforms[-1])
    return now,odom,ar.fp.tr.fc.planar(transforms[-1]),float(gaps[-1])


def readout(head,pair,table,k,selected,actions):
    """Recompute touched rows only, preserving the original two local routes."""
    out = {key:[] for key in ('still',*actions)}
    for indices in torch.from_numpy(selected).split(16384):
        votes = ar.fp.query(pair,table,indices)
        baseline = head.decide(votes,k)
        out['still'].append(baseline.numpy())
        i,j = table[indices//16,:2].T.long()
        z = indices%16
        for name,(a,b) in actions.items():
            left = a.index[i]
            right = b.index[j] if b is not None else torch.full_like(j,-1)
            live = ((left>=0)|(right>=0)).nonzero().flatten()
            result = baseline.clone()
            if len(live):
                changed = votes[live].clone()
                for slot,q,edit in ((0,left,a),(1,right,b)):
                    if edit is None:
                        continue
                    chosen = q[live]
                    keep = chosen>=0
                    changed[keep,slot] = edit.values[chosen[keep],z[live[keep]]]
                result[live] = head.decide(changed,k)
            out[name].append(result.numpy())
    return {name:np.concatenate(v) for name,v in out.items()}


def visible(pack,t):
    with np.load(pack['gt_paths'][t]) as f:
        truth = f['semantics'].ravel()
        mask = f['mask_camera'].ravel().astype(bool)
    idx = np.flatnonzero(mask & (truth<18))
    return idx,truth[idx]


def counts(truth,pred):
    return np.bincount(18*truth.astype(np.int64)+pred,minlength=18*18).reshape(18,18)


@torch.inference_mode()
def probe(seed,out):
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    pack,data = windows()
    model,meta,files = restore(seed)
    ref = controls(data,seed)
    previous = None
    rows = []
    for j,i in enumerate(data.ids[:3]):
        batch = window(data,j)
        now,odom,pose,dt = infer(model,batch)
        pair = (torch.zeros_like(now) if previous is None else previous,now)
        direct = model(return_loss=False,**batch)[0]
        if direct['sample_token']!=batch['token'][0]:
            raise ValueError('Original camera model returned different input')
        for k in range(5 if j in data.anchors else 1):
            ix,truth = visible(pack,i+k)
            table = ar.fp.indices(odom,k,200,200,'cpu')
            labels = readout(model.head,pair,table,k,ix,{})['still']
            exact = direct['occ_current'] if k==0 else direct['occ_future'][k-1]
            actual = counts(truth,labels)
            expected = ref[data.scenes[j],i,k]
            if not np.array_equal(actual.sum(1),expected.sum(1)) or not np.array_equal(exact.ravel()[ix],labels):
                raise ValueError('CPU direct forward or visible reference differs')
            rows.append((data.scenes[j],i,k,len(ix),0,int(abs(actual-expected).sum()//2)))
        previous = now
        print('check',seed,j,len(rows),rows[-1],round(monotonic()-tic,1),flush=True)
    out.mkdir(parents=True)
    stats.write(out/'parity.csv',('scene','anchor','step','visible','direct_mismatch','cuda_count_distance'),rows)
    files = (*files,Path(__file__),REFERENCE/'counts.csv.gz',camera.CACHE/'inputs.json',ar.MANIFEST)
    meta = dict(seed=seed,checkpoint=meta['sha256'],inputs={str(f):stats.digest(f) for f in files},
             table=stats.digest(out/'parity.csv'),threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(0)
    torch.manual_seed(0)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v216/probe'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    initialize()
    for seed in opt.seeds:
        probe(seed,opt.root/f'seed_{seed}')
