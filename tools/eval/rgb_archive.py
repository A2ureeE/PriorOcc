"""Read the registered CPU mini windows using only torch and ordinary tensors.

This adapter feeds the production CameraStudentCore. It exposes no validation
targets, precomputed visual features or test-time segmentation.
"""
from argparse import ArgumentParser
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp
from tools.eval.export_rgb_windows import digest
from tools.eval.foreground_cache import ForegroundTable

b = fp.tr.bench
adapter = importlib.import_module('_v7_real.priorocc_student_inputs')
core = importlib.import_module('_v7_real.priorocc_camera_core')
ROOT = Path('work_dirs/v131_stable')
MANIFEST = Path('experiment_reports/v131_inputs.json')
FOREGROUND = Path('work_dirs/v121_foreground.npy')
BASE = Path('work_dirs/v86_rgb.pt')
BACKBONE = Path('work_dirs/student_backbone.npz')


def open_shard(root,rec,*,verify=True):
    phase,start,n = rec['phase'],rec['start'],rec['n']
    if phase not in ('train','test') or not (0<n<=8) or start<0 or rec['name']!=f'{phase}_{start:03d}.pt':
        raise ValueError('Unexpected window shard')
    file = root/rec['name']
    if file.stat().st_size!=rec['bytes'] or (verify and digest(file)!=rec['sha256']):
        raise ValueError('Window archive changed')
    data = torch.load(file,map_location='cpu',weights_only=True,mmap=True)
    keys = adapter.INPUT_KEYS
    if phase=='train':
        keys = keys|{'gt','mask','lidar_path','lidar_depth'}
    if set(data)!=keys or len(data['token'])!=n or len(set(data['token']))!=n:
        raise ValueError('Unexpected fields or tokens in '+phase)
    if sha256('|'.join(data['token']).encode()).hexdigest()!=rec['tokens_sha256']:
        raise ValueError('Wrong window order')
    if any(len(v)!=n*(6 if key=='lidar_depth' else 1) for key,v in data.items()):
        raise ValueError('Mismatched window sizes')
    return data


def stack(rows):
    if not rows or len({r['token'] for r in rows})!=len(rows):
        raise ValueError('A batch needs distinct examples')
    if any(set(r)!=set(rows[0]) for r in rows):
        raise ValueError('Do not mix supervised and evaluation rows')
    return {k:([r[k] for r in rows] if k in ('token','lidar_path') else torch.stack([r[k] for r in rows]))
            for k in rows[0]}


class Windows:
    """Reference aligned tokens by global frame index, read only from a split."""
    def __init__(self,pack,split,*,root=ROOT,manifest=MANIFEST,verify=True,foreground=None):
        if split not in ('train','test') or (split=='test' and foreground is not None):
            raise ValueError('Teachers are for training only')
        meta = json.loads(manifest.read_text())
        if (meta['archive']!='RGB windows v2' or (meta['train'],meta['test'])!=(206,162)
                or set(meta['fields'])!=adapter.INPUT_KEYS):
            raise ValueError('Missing or incompatible mini export')
        self.split = split
        train,test = b.scene_split(pack['scenes'],5)
        split_ids = train if split=='train' else test
        scenes,anchors = fp.tr.fc.chronology(pack,split_ids)
        self.ids = [train[j] for j in anchors] if split=='train' else list(test)
        self.scenes = scenes
        self.anchors = set(anchors)
        self.foreground = ForegroundTable(foreground) if foreground is not None else None
        by_token = {Path(pack['gt_paths'][i]).parent.name:i for i in split_ids}
        if self.foreground is not None and set(self.foreground.index)!=set(by_token):
            raise ValueError('Expect exactly the six train scenes in the camera supervision file')
        self.weights = torch.as_tensor(meta['weights'],dtype=torch.float32) if split=='train' else None
        self.rows = {}
        self.depth = {}
        for rec in meta['shards']:
            if rec['phase']!=split:
                continue
            if rec['start']!=len(self.rows):
                raise ValueError('Missing shard or repeated range')
            data = open_shard(root,rec,verify=verify)
            d = data.pop('lidar_depth',None)
            for j,token in enumerate(data['token']):
                if token not in by_token or by_token[token] in self.rows:
                    raise ValueError('Repeated or out-of-split frame')
                row = {k:v[j] for k,v in data.items()}
                self.rows[by_token[token]] = row
                if d is not None:
                    self.depth[token] = (row,d[6*j:6*j+6])
        if len(self.rows)!=meta[split] or set(self.rows)!=set(self.ids):
            raise ValueError('Incorrect full mini anchor set')

    def frame(self,token,path,k,s2e):
        if self.split!='train' or token not in self.depth:
            raise ValueError('Unexpected request for training depth')
        row,d = self.depth[token]
        if (row['lidar_path']!=path or not np.array_equal(row['K'][1].numpy(),k)
                or not np.array_equal(row['s2e'][1].numpy(),s2e)):
            raise ValueError('Wrong camera or lidar alignment')
        return d

    def batch(self,ids):
        rows = [self.rows[int(i)] for i in ids]
        data = stack(rows)
        if self.foreground is not None:
            data['foreground_target'] = torch.stack([self.foreground[token] for token in data['token']])
        return data


def geometry(pack,split):
    from tools.eval.check_student_windows import reference_motion
    reference = reference_motion(pack)
    clock = fp.frame_times(pack)
    for i,row in split.rows.items():
        length = int(pack['has_prev'][i])
        length += int(length>0 and pack['has_prev'][i-1])
        if row['image_valid'].tolist()!=[length>0,True]:
            raise ValueError('Wrong history validity')
        for back in range(2):
            j = i-back
            if back==0 or length>0:
                for key in ('K','s2e'):
                    if not torch.equal(row[key][1-back],pack[key][j]):
                        raise ValueError('Camera geometry mismatch')
            elif row['rgb'][0].any():
                raise ValueError('Nonzero missing history')
            if back<length:
                delta,gap = reference[j],clock[j]-clock[j-1]
            else:
                delta,gap = torch.eye(4),0.
            if not torch.equal(row['prev2cur'][1-back],delta) or float(row['gaps'][1-back])!=gap:
                raise ValueError('History transform mismatch')


def audit(out,cache=BASE):
    if out.exists():
        raise FileExistsError(out)
    pack,train,_,labels,masks = b.load_mini(cache,5)
    pack.pop('feats')
    known = torch.load('work_dirs/student_batches.pt',weights_only=True,map_location='cpu')
    counts = {}
    for split in ('train','test'):
        bank = Windows(pack,split,foreground=FOREGROUND if split=='train' else None)
        geometry(pack,bank)
        if split=='train':
            torch.testing.assert_close(bank.weights,b.occupied_weights(labels,masks,train),atol=1.e-6,rtol=1.e-6)
            for i,row in bank.rows.items():
                for k in range(5):
                    if (not torch.equal(row['gt'][k],labels[i+k]) or
                            not torch.equal(row['mask'][k],masks[i+k])):
                        raise ValueError('Supervision mismatch')
                if not torch.equal(bank.depth[row['token']][1],pack['lidar_d'][i]):
                    raise ValueError('LiDAR cache mismatch')
        example = known[split]
        by_token = {row['token']:i for i,row in bank.rows.items()}
        data = bank.batch([by_token[t] for t in example['token']])
        # The old fixture used FP32 inversion of global matrices. All motion
        # in this export was checked above against the raw LiDAR poses instead.
        legacy = (data['prev2cur']-example['prev2cur']).abs()
        for key in adapter.INPUT_KEYS-{'token','prev2cur'}:
            if not torch.equal(data[key],example[key]):
                raise ValueError('Recorded fixture differs in '+key)
        adapter.prepare_inputs(data,'cpu',training=(split=='train'))
        if split=='train':
            target = adapter.prepare_targets(data,bank,'cpu')
            if not torch.equal(example['lidar_depth'],target.lidar_depth):
                raise ValueError('Invalid training projector')
        counts[split] = dict(windows=len(bank.ids),history_pairs=sum(int(x['image_valid'][0]) for x in bank.rows.values()),
            rows_checked_with_recorded_rgb=len(data['token']),targets=5*len(bank.ids) if split=='train' else 0,
            old_pose_max_difference=float(legacy.max()),keys=sorted(data))
        print(split,counts[split],flush=True)
        del bank
    with out.open('x') as f:
        json.dump(dict(input_manifest=digest(MANIFEST),foreground=digest(FOREGROUND),**counts),f,indent=2)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v131_audit.json'))
    args = ap.parse_args()
    audit(args.out)
