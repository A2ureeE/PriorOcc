"""Fixed-17 current and causal future evaluation for unfiltered forecast infos.

The returned numbers are percentages. Pool camera-visible confusion counts
over frames before computing IoU. The empty-union score is zero. Never choose
between predictions using GT, even when additional modes are present.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


HORIZONS = (.5,1.,1.5,2.)
DYNAMIC = (2,3,4,5,6,7,9,10)
CLASSES = dict(bicycle=2,car=4,motorcycle=6,ped=7,cone=8,truck=10,road=11,sidewalk=13)


def timeline(infos):
    """Validate the 3+4 windows independently of availability of forecast GT."""
    tokens = [f['token'] for f in infos]
    if len(set(tokens))!=len(tokens):
        raise ValueError('Duplicate frame token')
    times = np.asarray([f['timestamp'] for f in infos],dtype=np.float64)/1.e6
    scenes = [f['scene_token'] for f in infos]
    if not np.isfinite(times).all():
        raise ValueError('Nonfinite timestamp')
    valid = set()
    for i,info in enumerate(infos):
        if (i>=2 and i+4<len(infos) and len(set(scenes[i-2:i+5]))==1 and
                np.all(np.diff(times[i-2:i+5])>0) and
                np.all(np.abs(times[i-2:i+5]-times[i]-np.arange(-2,5)*.5)<=.3)):
            valid.add(i)
        fc = info.get('forecast')
        if (i in valid)!=(fc is not None):
            raise ValueError(f'Forecast eligibility mismatch at {tokens[i]}')
        if fc is None:
            continue
        if (tuple(fc['horizons_sec'])!=HORIZONS or list(fc['history_tokens'])!=tokens[i-2:i+1] or
                list(fc['future_tokens'])!=tokens[i+1:i+5] or len(fc['future_occ_paths'])!=4):
            raise ValueError(f'Forecast metadata mismatch at {tokens[i]}')
        for k,path in enumerate(fc['future_occ_paths'],1):
            if Path(path).name!=tokens[i+k]:
                raise ValueError(f'Wrong GT token at {tokens[i]} step {k}')
    if not valid:
        raise ValueError('No complete 3+4 histories')
    return valid


def scores(cm):
    a = np.asarray(cm,dtype=np.int64)
    if a.shape!=(18,18) or a.min()<0 or not a.sum():
        raise ValueError('Expected a nonempty 18 by 18 confusion matrix')
    tp = a.diagonal()
    iou = 100.*tp/np.maximum(1,a.sum(0)+a.sum(1)-tp)
    occupied = a[:17,:17].sum()
    union = a.sum()-a[17,17]
    return dict(mIoU=float(iou[:17].mean()),geo=float(100.*occupied/max(1,union)),
                dynamic8=float(iou[list(DYNAMIC)].mean()),
                **{name:float(iou[c]) for name,c in CLASSES.items()})


def summarize(counts,frames,anchors):
    if len(counts)!=5 or not 0<anchors<=frames:
        raise ValueError('Expected current and four valid horizons')
    current,*future = map(scores,counts)
    result = dict(frames_3d=int(frames),anchors_4d=int(anchors))
    for key,value in current.items():
        result[key+'_3d'] = value
        for h,step in zip(HORIZONS,future):
            result[f'{key}_{h}s'] = step[key]
        result[key+'_avg'] = float(np.mean([s[key] for s in future]))
    return result


def histogram(pred,gt,visible):
    if isinstance(pred,(list,tuple)):
        if len(pred)!=1:
            raise ValueError('Need one prediction per frame')
        pred = pred[0]
    if hasattr(pred,'detach'):
        pred = pred.detach().cpu().numpy()
    p = np.asarray(pred)
    if p.shape==(1,*gt.shape):
        p = p[0]
    if (gt.ndim!=3 or visible.shape!=gt.shape or p.shape!=gt.shape or p.dtype.kind not in 'iu'
            or gt.dtype.kind not in 'iu' or np.any((p<0)|(p>=18))):
        raise ValueError('Expected matching XYZ class IDs and camera mask')
    keep = np.asarray(visible,dtype=bool) & (gt>=0) & (gt<18)
    joint = gt[keep].astype(np.int32)*18+p[keep].astype(np.int32)
    return np.bincount(joint,minlength=324).reshape(18,18)


def evaluate(infos,results,root=None):
    """Accept a list or an iterator. Cache only the adjacent GT window."""
    anchors = timeline(infos)

    @lru_cache(maxsize=5)
    def load(i):
        path = Path(infos[i]['occ_path'])
        if path.name!=infos[i]['token']:
            raise ValueError('Current GT token mismatch')
        if not (path/'labels.npz').is_file() and root is not None:
            if path.parts[:2]==('data','nuscenes'):
                path = Path(root).joinpath(*path.parts[2:])
            elif not path.is_absolute():
                path = Path(root)/path
        with np.load(path/'labels.npz',allow_pickle=False) as labels:
            return labels['semantics'],labels['mask_camera']

    counts = np.zeros((5,18,18),dtype=np.int64)
    records = iter(results)
    for i,info in enumerate(infos):
        r = next(records,None)
        if (not isinstance(r,dict) or 'occ_current' not in r or
                r.get('sample_token',info['token'])!=info['token']):
            raise ValueError(f'Prediction missing or out of order at {i}')
        counts[0] += histogram(r['occ_current'],*load(i))
        if i not in anchors:
            continue
        if tuple(r.get('horizons_sec',HORIZONS))!=HORIZONS or len(r.get('occ_future',()))!=4:
            raise ValueError(f'Missing or mismatched future predictions at {i}')
        for k,pred in enumerate(r['occ_future'],1):
            counts[k] += histogram(pred,*load(i+k))
    sentinel = object()
    if next(records,sentinel) is not sentinel:
        raise ValueError('Too many predictions')
    return summarize(counts,len(infos),len(anchors))
