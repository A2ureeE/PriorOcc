"""Online 3D + four-step forecast. Runtime takes no GT, cache or future frames.

Call push with six normalized RGBs, calibrated frustum and prev-to-current
delta (None at a scene boundary). A teacher additionally needs an offline
17-channel segmentation. v9.7 direct-prior variants also require a mapped
17-channel histogram. The other students, including v9.7 supervise, use RGB alone.
The CLI compares the real RGB path with the archived feature-cache scores.
"""
import argparse
from collections import deque
from copy import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_semantic_transport as tr
from tools.eval import transport_kernel as fast
from tools.eval.check_priorocc_v7_images import rgb, source, pixels, normalized
from tools.eval.forecast_semantic_risk import Head
from tools.eval.forecast_paths import PathHead, METHODS, FIXED, SUPPORTED, check_inputs, frame_times, VISIBILITY_METHODS, PILLARS
from tools.eval import path_kernel, ego_motion


class Stream:
    def __init__(self, backbone, checkpoint, routes, method):
        meta = json.loads(routes.read_text())
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Route and checkpoint mismatch')
        self.encoder = source.FrozenFlashOccBackbone(backbone).eval().cuda()
        net = tr.bench.RealV7BenchModel(meta['model'],self.encoder.depth_w,self.encoder.depth_b)
        net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        self.model = net.eval().cuda()
        params = meta['routes'][method]
        self.risk = None
        self.paths = None
        self.current_only = method=='current'
        self.read_rays = method in VISIBILITY_METHODS
        if self.current_only and not self.model.student:
            raise ValueError('Current image control requires a single-frame student')
        self.ego = meta.get('ego','inertia')
        if method in METHODS+FIXED+PILLARS:
            if meta['model'] not in SUPPORTED:
                raise ValueError('Paired observations require at most one internal history frame')
            self.paths = path_kernel.prepare(PathHead.restore(method,params).eval().cuda())
        elif isinstance(params,dict):
            head = Head(torch.tensor(params['weights']),True)
            self.risk = torch.tensor([params['bias'],params['conflict']],device='cuda')
        else:
            head = tr.Transport(method)
            with torch.no_grad():
                head.routes.copy_(torch.tensor(params))
        if self.paths is None:
            self.lookup = fast.prepare(head.eval().cuda())
        self.reset()

    @classmethod
    def from_student(cls, student):
        """A saved joint RGB student already owns its backbone and both heads."""
        if (student.training or student.projector is not None or student.spatial.requires_prior
                or not student.spatial.student or student.head.mode!='flux'
                or student.head.occupancy.mode!='dual'):
            raise ValueError('Expected a self-contained eval-mode RGB student with fixed_flux')
        result = cls.__new__(cls)
        result.model = student.spatial
        result.encoder = student.encoder
        result.paths = path_kernel.prepare(student.head)
        result.risk = None
        result.current_only = not getattr(student,'use_history',True)
        result.read_rays = False
        result.ego = 'acceleration'
        result.reset()
        return result

    def reset(self):
        self.window = deque(maxlen=3)
        self.deltas = deque([np.eye(4),np.eye(4)],maxlen=2)
        self.gaps = deque(maxlen=2)
        self.state = None
        self.length = 0
        self.previous = None

    def _read_paths(self,pair,motion,first):
        """One optional readout boundary shared by the streaming RGB front ends."""
        return path_kernel.predict(pair,motion,self.paths,first)

    @torch.inference_mode()
    def push_pixels(self, views, s2e, intrinsics, delta=None, *, elapsed=None):
        """Causal RGB-only entry for CameraReader output and resized intrinsics.

        Views are in sensor order, calibrated into this reference ego frame.
        Use delta=None to start a scene. Otherwise delta maps the previous
        ego coordinates into this one, elapsed is the *past* gap in seconds.
        """
        if self.model.requires_prior:
            raise ValueError('Use the explicit prior input for external-prior checkpoints')
        if views.shape!=(6,256,704,3) or views.dtype!=torch.uint8:
            raise ValueError('Expected six 256x704 RGB byte images')
        if s2e.shape!=(6,4,4) or intrinsics.shape!=(6,3,3):
            raise ValueError('Expected six calibrated poses and resized intrinsics')
        rgb_views = normalized(views,'cuda')
        points = tr.bench.make_frustum_ego(s2e,intrinsics,'cuda')
        return self.push(rgb_views,points,delta,elapsed=elapsed,calibration=(s2e,intrinsics))

    @torch.inference_mode()
    def push(self, images, frustum, delta, prior=None, *, elapsed=None, calibration=None):
        """elapsed is the measured duration in seconds of the *past* increment."""
        if self.model.requires_prior != (prior is not None):
            raise ValueError('Prior input does not match checkpoint')
        if delta is None:
            self.reset()
        elif not self.length:
            raise ValueError('First observation must start a sequence')
        else:
            if np.shape(delta)!=(4,4) or not np.isfinite(delta).all():
                raise ValueError('Expected a finite previous-to-current 4x4 transform')
            if self.ego!='inertia':
                if elapsed is None or not .1 < elapsed < 1.:
                    raise ValueError('Expected the previous-to-current duration in seconds')
                self.gaps.append(elapsed)
            self.deltas.append(np.array(delta,dtype=np.float32))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            features = (self.encoder(images,return_scales=True) if hasattr(self.model,'subcell')
                        else self.encoder(images))
        pose = torch.as_tensor(delta) if self.state is not None else None
        y, dp, _, self.state = self.model.forward_frame(features,prior,frustum,self.state,pose)
        full = y[0].softmax(-1).half().contiguous()
        del y
        self.length = min(3,self.length+1)
        if self.paths is not None:
            first = self.previous is None
            pair = (full if first else self.previous,full)
            if self.read_rays:
                if calibration is None:
                    raise ValueError('Need current camera matrices for ray visibility')
                from tools.eval.history_visibility import visibility
                pair += (visibility(dp,*calibration,frustum),)
            del dp
            self.previous = None if self.current_only else full
            motion = self.deltas[-1]
            if len(self.gaps)==2:
                motion = ego_motion.extrapolate(self.deltas,self.gaps,self.ego)
            return self._read_paths(pair,motion,first)
        # Store a second readout only for models whose oldest output could
        # otherwise depend on a fourth frame. Reuse the current RGB features.
        single = full
        if pose is not None:
            y = self.model.forward_frame(features,prior,frustum)[0]
            single = y[0].softmax(-1).half().contiguous()
            del y
        self.window.append((single,full))
        n = len(self.window)
        hist = (self.window[0][0], self.window[-2][1] if n>1 else full, full)
        return fast.predict(hist,list(self.deltas),self.lookup,n,self.risk)


@torch.inference_mode()
def validate(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads(args.routes.read_text())
    pack,_,ids,labels,masks = tr.bench.load_mini(args.cache,meta['fold'])
    check_inputs(meta,pack)
    times = frame_times(pack) if meta.get('ego','inertia')!='inertia' else None
    scenes,anchors = tr.fc.chronology(pack,ids)
    records = source.build_index()
    if [r['gt_path'] for r in records]!=pack['gt_paths']:
        raise ValueError('Unexpected frame order')
    if args.method=='all_paths':
        if not set(meta['routes']).issubset(METHODS+FIXED+PILLARS):
            raise ValueError('Expected paired path heads')
        # CPU bytes only. One complete model and one history live at a time.
        frames = {i:pixels(records[i]) for i in ids}
        methods = list(meta['routes'])
    else:
        frames = None
        methods = [args.method]
    for method in methods:
        current = copy(args)
        current.method = method
        if frames is not None:
            current.out = args.out/method
        _measure(current,meta,pack,ids,labels,masks,scenes,anchors,records,times,frames)


def _measure(args,meta,pack,ids,labels,masks,scenes,anchors,records,times,frames):
    model = Stream(args.backbone,args.checkpoint,args.routes,args.method)
    rows = []
    counts = {}
    for j,i in enumerate(ids):
        delta = pack['prev2cur'][i].numpy() if j and scenes[j]==scenes[j-1] else None
        q = tr.bench.external_input(model.model,pack,i,'cuda') if model.model.requires_prior else None
        images = rgb(records[i],'cuda') if frames is None else normalized(frames[i],'cuda')
        points = tr.bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        elapsed = times[i]-times[ids[j-1]] if times is not None and delta is not None else None
        y = model.push(images,points,delta,q,elapsed=elapsed,calibration=(pack['s2e'][i],pack['K'][i]))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns()-start)/1e6
        peak = torch.cuda.max_memory_allocated()/2**20
        rows.append(dict(frame=i,scene=scenes[j],length=model.length,eligible=j in anchors,
                         ms=elapsed,peak_mib=peak))
        pred = y.cpu().numpy()
        del y
        for k in range(5 if j in anchors else 1):
            t = ids[j+k]
            gt = labels[t].numpy()
            valid = masks[t].numpy() & (gt<18)
            cm = np.bincount(18*gt[valid].astype(np.int32)+pred[k][valid],minlength=324).reshape(18,18)
            counts[k] = counts.get(k,0)+cm
    with (args.routes.parent/'metrics.csv').open() as f:
        reference = {int(float(r['seconds'])*2):float(r['miou17']) for r in csv.DictReader(f)
                     if r['method']==args.method and int(r['seed'])==meta['seed'] and
                     (r['scene']=='full_3d' or r['scene']=='all' and float(r['seconds'])>0)}
    summary = []
    for k, cm in counts.items():
        stats = tr.fc.metrics(cm)
        diff = stats['miou17']-reference[k]
        if abs(diff)>.01:
            raise ValueError(f'RGB replay mismatch {k} {diff}')
        summary.append(dict(model=meta['model'],seed=meta['seed'],method=args.method,seconds=k*.5,
                            frames=len(ids) if not k else len(anchors),delta=diff,**stats))
    args.out.mkdir(exist_ok=False,parents=True)
    for name,data in (('timings',rows),('metrics',summary)):
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            w = csv.DictWriter(f,list(data[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    ready = [r for r in rows[5:] if r['length']==3]
    print(meta['model'],args.method,len(ready),'median, p90',np.percentile([r['ms'] for r in ready],[50,90]),
          'peak',max(r['peak_mib'] for r in rows),'scores',[round(r['miou17'],5) for r in summary])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--routes',type=Path,required=True)
    ap.add_argument('--method',choices=('blind','semantic','uncertainty','calibrated','all_paths',*METHODS,*FIXED,*PILLARS),required=True)
    ap.add_argument('--backbone',type=Path,default=source.CKPT_PATH)
    ap.add_argument('--cache',type=Path,default=tr.bench.CACHE_FILE)
    ap.add_argument('--out',type=Path,required=True)
    validate(ap.parse_args())
