"""Run the registered loader once per full mini window with no external priors.

This is an explicit CPU bridge between the legacy data stack and current
PyTorch. All four held-out scenes are exported without accessing targets.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.export_student_batches import batch,check_batch,class_weights,datasets


def digest(path):
    hasher = sha256()
    with path.open('rb') as file:
        for buf in iter(lambda:file.read(1<<20),b''):
            hasher.update(buf)
    return hasher.hexdigest()


def export(root,out,report):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1':
        raise ValueError('Use the CPU data environment')
    if out.exists() or report.exists():
        raise FileExistsError('Choose a fresh export and report')
    torch.set_num_threads(1)
    begin = time.perf_counter()
    from projects.mmdet3d_plugin.models.model_utils.priorocc_student_inputs import (
        INPUT_KEYS,LidarProjector,prepare_targets)
    with TemporaryDirectory(prefix='mini_bridge_') as tmp:
        (train,_),(test,_),_ = datasets(root,Path(tmp),prior_usage='none')
        projector = LidarProjector.from_infos(train.data_infos,train.sensors,train.data_root)
        weights = class_weights(train)
        out.mkdir(parents=True,exist_ok=False)
        records,tokens = [],set()
        for phase,ds in [('train',train),('test',test)]:
            for start in range(0,len(ds),8):
                pos = ds.anchor_indices[start:start+8]
                if phase=='train':
                    data = batch(ds,pos)
                    data['lidar_depth'] = prepare_targets(data,projector,'cpu').lidar_depth
                    if set(data)!=INPUT_KEYS|{'gt','mask','lidar_path','lidar_depth'}:
                        raise ValueError('Expected only RGB, training GT and LiDAR')
                else:
                    fail = AssertionError('Attempted to open a held-out target')
                    with patch('numpy.load',side_effect=fail),patch('numpy.fromfile',side_effect=fail):
                        data = batch(ds,pos)
                    if set(data)!=INPUT_KEYS:
                        raise ValueError('Test split must contain causal RGB inputs only')
                n = len(pos)
                check_batch(data,n)
                if len(set(data['token'])-tokens)!=n or torch.cuda.is_initialized():
                    raise ValueError('Duplicate anchor or unexpected device')
                tokens.update(data['token'])
                path = out/f'{phase}_{start:03d}.pt'
                with path.open('xb') as f:
                    torch.save(data,f)
                records.append(dict(phase=phase,start=start,n=n,name=path.name,bytes=path.stat().st_size,
                         sha256=digest(path),tokens_sha256=sha256('|'.join(data['token']).encode()).hexdigest()))
                del data
                if start%40==0 or start+n==len(ds):
                    print(phase,start+n,len(ds),round(time.perf_counter()-begin,1),flush=True)
    summary = dict(archive='RGB windows v2',train=206,test=162,torch=str(torch.__version__),
                   elapsed_s=time.perf_counter()-begin,fields=sorted(INPUT_KEYS),
                   weights=weights.tolist(),shards=records)
    with report.open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print('All windows',len(tokens),'bytes',sum(r['bytes'] for r in records))


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    ap.add_argument('--out',type=Path,default=Path('work_dirs/v131_stable'))
    ap.add_argument('--report',type=Path,default=Path('experiment_reports/v131_inputs.json'))
    args = ap.parse_args()
    export(args.root,args.out,args.report)
