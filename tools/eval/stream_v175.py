"""Score sequential camera windows without retaining a dataset of prediction grids."""
from functools import lru_cache
from pathlib import Path
import runpy
import numpy as np

JOINT = Path(__file__).resolve().parents[2]/'projects/mmdet3d_plugin/core/evaluation/priorocc_joint.py'
protocol = runpy.run_path(str(JOINT))


def accumulate(dataset,predictions):
    if dataset.split!='val' or len(dataset.infos)!=len(dataset):
        raise ValueError('Scoring requires unfiltered validation scenes')
    good = protocol['timeline'](dataset.infos)
    target = lru_cache(maxsize=5)(dataset.targets)
    outputs = iter(predictions)
    n = len(dataset)
    counts = np.zeros((n,5,18,18),dtype=np.int32)
    for i in range(n):
        record = next(outputs,None)
        if (not isinstance(record,dict) or record.get('sample_token')!=dataset.infos[i]['token']
                or tuple(dataset.valid[i])!=(True,)+(i in good,)*4
                or 'occ_current' not in record or len(record.get('occ_future',()))!=4
                or tuple(record.get('horizons_sec',protocol['HORIZONS']))!=protocol['HORIZONS']):
            raise ValueError(f'Unexpected prediction or eligibility at position {i}')
        for k,grid in enumerate((record['occ_current'],*record['occ_future'])):
            if k==0 or i in good:
                counts[i,k] = protocol['histogram'](grid,*target(i+k))
    sentinel = object()
    if next(outputs,sentinel) is not sentinel:
        raise ValueError('Surplus predictions')
    summary = protocol['summarize'](counts.sum(0,dtype=np.int64),n,len(good))
    active = np.array([i in good for i in range(n)])
    if not np.array_equal(counts.sum((2,3))>0,np.asarray(dataset.valid)):
        raise ValueError('Unexpected empty or ineligible counts')
    current = counts[active,0].sum(0,dtype=np.int64)
    summary.update({k+'_matched_3d':v for k,v in protocol['scores'](current).items()})
    summary['loaded_targets'] = target.cache_info().misses
    target.cache_clear()
    return summary,counts


def save_counts(path,dataset,counts):
    """Tokens identify rows. No raw image, prediction volume or future pose is exported."""
    if len(counts)!=len(dataset) or counts.shape[1:]!=(5,18,18):
        raise ValueError('Incomplete score archive')
    with Path(path).open('xb') as f:
        np.savez_compressed(f,counts=counts,tokens=np.asarray(dataset.tokens,dtype='U'),
                            scenes=np.asarray(dataset.scenes,dtype='U'),valid=np.asarray(dataset.valid,dtype=bool))


def compare_mini(counts,dataset,original,seed):
    """Exact raw matrix differences against fixed v150 reference, by scene and step."""
    import csv
    import gzip
    if len(dataset)!=162 or seed not in (0,1):
        raise ValueError('Only the paired mini reference is applicable here')
    idx = np.argwhere(np.asarray(dataset.valid))
    with gzip.open(original,'rt') as f:
        rows = [r for r in csv.reader(f) if r[0]==str(seed)]
    if len(rows)!=len(idx) or len(rows)!=714:
        raise ValueError('Unexpected reference length')
    maxima = [0]*5
    mismatch = [0]*5
    offset = {}
    for (i,k),r in zip(idx,rows):
        scene = dataset.scenes[i]
        if (r[1]!=scene or int(r[5])!=k or int(r[3])-int(r[2])!=k
                or r[4]!='fixed_flux' or int(r[2])-i!=offset.setdefault(scene,int(r[2])-i)):
            raise ValueError('Reference order mismatch')
        a = np.asarray(r[6:],dtype=np.int64).reshape(18,18)
        b = counts[i,k]
        if not np.array_equal(a.sum(1),b.sum(1)):
            raise ValueError('Ground-truth class counts changed')
        delta = int(np.abs(a-b).max())
        maxima[k] = max(maxima[k],delta)
        mismatch[k] += int(delta>0)
    return dict(rows=len(rows),mismatched_matrices=mismatch,maximum_count_difference=maxima)
