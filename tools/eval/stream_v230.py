"""Causal B1 inference from six RGB rasters with a cached preceding observation.

Inputs are CPU uint8 256 x 704 frames, calibration and two measured ego
increments. No image or BEV feature archive. One spatial calculation per
observation, and a single temporal call to return five dense label volumes.
"""
from pathlib import Path
import json
import numpy as np
import torch
from tools.eval import train_v226 as experiment, mass_v229 as mass

c,t = experiment.cmp,experiment.t
digest,require = t.cache.digest,t.require
DTYPE = {'fp32':torch.float32,'fp16':torch.float16,'bf16':torch.bfloat16}
REGISTRY = dict(native='v223',top2='v223',other='v223',trim_ground='v223',
                all_restore='v229',paired_0='v226',independent_0='v226',constant_0='v226')


def report(arm,base=Path('experiment_reports')):
    if arm not in REGISTRY:
        raise ValueError('Unknown inference variant')
    path = base/REGISTRY[arm]/arm
    record = json.loads((path/'results.json').read_text())
    require(not record['smoke'] and record['counts']==digest(path/'counts.npz')
            and record['camera']==digest(t.cache.REPORT),'Unverified training and test record')
    return path,record


def heads(meta,device):
    result = {}
    for s in t.SEEDS:
        row = meta['training'][str(s)]
        require(row['seed']==s and len(row['losses'])==6,'Unknown time head')
        original = t.fp.PathHead.restore('fixed_flux',row['config']).eval().to(device)
        result[s] = t.kernel.prepare(original)
    return result


def geometry(inputs):
    """Only observed transforms are accepted, including the two-frame cold start."""
    k,pose,delta,gaps = inputs
    if (k.shape!=(1,6,3,3) or pose.shape!=(1,6,4,4) or delta.shape!=(2,4,4) or gaps.shape!=(2,)
            or min(gaps)<0 or (gaps[1]==0. and gaps[0]!=0.)):
        raise ValueError('Invalid camera geometry')
    motion = t.ego_motion.extrapolate(delta,gaps,'acceleration') if gaps[0]>0 else delta[1]
    return motion,bool(gaps[1]==0.)


def observations(table,j):
    k,pose = (torch.as_tensor(table[x][j:j+1]) for x in ('K','lidar'))
    return k,pose,table['prev2cur'][j],table['gaps'][j]


class CameraStream:
    def __init__(self,model,arm,precision,device='cuda'):
        path,info = report(arm)
        source = info['provenance']
        require(source['source']==model.signature['checkpoint'],'Unmatched spatial model')
        self.device,self.arm,self.model = device,arm,model
        self.heads = heads(info,device)
        self.metadata = digest(path/'results.json')
        self.dtype = DTYPE[precision]
        self.net,self.ground = None,None
        if REGISTRY[arm]=='v226':
            weights = Path('work_dirs/v226')/(arm+'.pt')
            require(source['checkpoint']==digest(weights) and source['arm']+'_0'==arm,
                    'Adapter does not match report')
            self.net = experiment.restore(model,source['support'],source['arm'],0,None,weights,device)
        elif arm in ('other','trim_ground'):
            self.ground = c.train_weight().to(device)
            require(source['ground_fold_average']==self.ground.tolist(),'Unknown training ground fit')
        self.reset()

    def reset(self):
        self.previous = None

    def grid(self,x,k,p):
        if self.net is not None:
            return self.net.lift(x,k,p)
        if self.arm=='all_restore':
            xyz = t.space.frustum(k,p)
            depth,visual = t.space.distributions(self.model,x)
            return mass.pool(xyz,depth,visual,self.arm,None)
        return c.quick.lift(self.model,x,k,p,self.arm,self.ground)

    def mixed(self):
        return torch.autocast('cuda',dtype=self.dtype,enabled=self.dtype!=torch.float32)

    @torch.inference_mode()
    def step(self,rgb,calibration,seed=0):
        if rgb.shape!=(6,256,704,3) or rgb.dtype!=torch.uint8 or rgb.device.type!='cpu':
            raise ValueError('Expected one host RGB observation')
        pose,cold = geometry(calibration)
        if cold:
            self.reset()
        elif self.previous is None:
            raise ValueError('A chronological frame cannot start mid-scene')
        k,p = (q.to(self.device,non_blocking=True) for q in calibration[:2])
        with self.mixed():
            x = t.cache.features(self.model,rgb.to(self.device,non_blocking=True))
        # Geometry, image prior, reduction and class probabilities stay FP32.
        bev = self.grid(x.float(),k,p)
        with self.mixed():
            prob = self.model.spatial(bev.contiguous(memory_format=torch.channels_last))[0]
        now = prob.float().softmax(-1).half().contiguous()
        pair = (now if cold else self.previous,now)
        result = t.kernel.predict(pair,pose,self.heads[seed],first=cold)
        self.previous = now
        return result,pair,pose,cold
