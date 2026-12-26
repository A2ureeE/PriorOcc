"""Measure six-camera prior cost and prediction drift on the same causal streams.

Labels are read only after prediction. Freeze weights, calibration, past poses
and readout. Include repeat runs of identical inputs to bound numerical jitter.
"""
import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_live_prior as live
from tools.eval.report_priorocc_joint import detail


def differences(y, ref, gt, mask):
    if not (y.shape==ref.shape==gt.shape==mask.shape):
        raise ValueError('Unaligned volumes')
    keep = mask.astype(bool) & (gt<18)
    delta = y!=ref
    changed = delta & keep
    cm = np.bincount(18*gt[keep].astype(np.int32)+y[keep],minlength=324).reshape(18,18)
    return cm, np.array([delta.size,delta.sum(),keep.sum(),changed.sum(),
                         (changed & ((y==17)!=(ref==17))).sum()],dtype=np.int64)


class Audit:
    def __init__(self, reference, write, output):
        self.reference = reference
        self.write = write
        self.output = output
        self.counts = np.zeros((5,18,18),dtype=np.int64)
        self.drift = np.zeros((5,5),dtype=np.int64)
        self.rows = []
        self.done = set()

    def begin(self,pack,ids):
        scenes,anchors = live.stream.tr.fc.chronology(pack,ids)
        if len(ids)!=162 or len(anchors)!=138 or len(set(scenes))!=4:
            raise ValueError('Unexpected development protocol')
        self.anchors = {ids[j] for j in anchors}
        self.ids = ids
        self.paths = pack['gt_paths']
        self.scenes = dict(zip(ids,scenes))
        return [[i for i in ids if self.scenes[i]==s] for s in sorted(set(scenes))]

    def observe(self,i,pred):
        if i in self.done or i not in self.scenes:
            raise ValueError('Repeated or foreign frame')
        self.done.add(i)
        steps = 5 if i in self.anchors else 1
        values = pred[:steps].byte().contiguous().cpu().numpy()
        if values.max()>17:
            raise ValueError('Invalid predicted label')
        if self.write:
            self.reference[i] = values
        for k,y in enumerate(values):
            if self.scenes[i+k]!=self.scenes[i]:
                raise ValueError('Crossed scene boundary')
            with np.load(self.paths[i+k]) as data:
                cm,drift = differences(y,self.reference[i][k],data['semantics'],data['mask_camera'])
            self.counts[k] += cm
            self.drift[k] += drift
            self.rows.append((self.scenes[i],i,i+k,k,*drift,*cm.flat))

    def finish(self):
        if self.done!=set(self.ids) or len(self.rows)!=162+4*138:
            raise ValueError('Incomplete paired replay')
        keys = ['voxels','changed','valid','changed_valid','changed_geometry_valid']
        with gzip.GzipFile(filename=str(self.output),mode='xb',mtime=0) as z,io.TextIOWrapper(z,newline='') as f:
            csv.writer(f,lineterminator='\n').writerows([
                ['scene','anchor','target','step',*keys,*(f'gt{i}_pred{j}' for i in range(18) for j in range(18))],
                *self.rows])
        return [dict(seconds=k*.5,frames=138 if k else 162,
                     **dict(zip(keys,map(int,self.drift[k]))),
                     **live.stream.tr.fc.metrics(cm),**detail(cm)) for k,cm in enumerate(self.counts)]


def run(args):
    args.out.mkdir(exist_ok=False,parents=True)
    root = args.out
    bank = {}
    summary = {}
    meta = json.loads(args.routes.read_text())
    if meta['fold']!=5 or meta['model'] not in live.bench.PRIOR_INPUTS:
        raise ValueError('Expected a direct prior checkpoint')
    with (args.routes.parent/'metrics.csv').open() as f:
        scores = {int(float(r['seconds'])*2):float(r['miou17']) for r in csv.DictReader(f)
                  if r['method']=='fixed_flux' and int(r['seed'])==meta['seed'] and
                  (r['scene']=='full_3d' or r['scene']=='all' and float(r['seconds'])>0)}
    # Reverse the order of the three online modes across seeds.
    modes = live.LIVE_MODES if not meta['seed']%2 else live.LIVE_MODES[::-1]
    for key in ['mmap','repeat','png',*modes]:
        args.mode = 'mmap' if key=='repeat' else key
        args.out = root/(key+'.json')
        audit = Audit(bank,key=='mmap',root/(key+'.csv.gz'))
        gc.collect()
        torch.cuda.empty_cache()
        live.run(args,audit)
        report = json.loads(args.out.read_text())
        ev = report['evaluation']
        if key=='mmap' and max(abs(r['miou17']-scores[k]) for k,r in enumerate(ev))>.01:
            raise ValueError('First RGB replay does not reproduce the archived readout')
        summary[key] = dict(miou3d=ev[0]['miou17'],miou4d=np.mean([r['miou17'] for r in ev[1:]]),
                            geo3d=ev[0]['geo'],geo4d=np.mean([r['geo'] for r in ev[1:]]),
                            changed=sum(r['changed_valid'] for r in ev),valid=sum(r['valid'] for r in ev),
                            prior_l1=report['prior_mean_cell_l1_vs_png'],**report['latency'])
        print(key,summary[key],flush=True)
        del audit
    with (root/'summary.json').open('x') as f:
        json.dump(dict(seed=meta['seed'],model=meta['model'],checkpoint=meta['sha256'],
                       routes=hashlib.sha256(args.routes.read_bytes()).hexdigest(),
                       segmentation=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                       modes=summary),f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','routes','cache','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.set_defaults(config=live.seg.CONFIG,weights=live.seg.WEIGHTS,transformers_site=live.seg.SITE,
                   device=torch.device('cuda'))
    run(p.parse_args())
