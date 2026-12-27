"""Causal M2 window with the same image archive and calibration as M1."""
from pathlib import Path
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import tables_v211 as table, stereo_v276 as stereo
require = table.require


def metadata(root,splits):
    """Recover per-camera *observed* poses only, with independent identity checks."""
    result = {}
    for name,dataset in zip(('train','test'),table.windows.build_datasets(root,'v1.0-mini',check_files=False)):
        info = splits[name].geometry
        raw = table.reg.Raw(root,dataset)
        require(tuple(r['token'] for r in dataset.infos)==tuple(info['tokens'])
                and tuple(r['scene_name'] for r in dataset.infos)==tuple(info['scenes'])
                and tuple(table.windows.CAMERAS)==tuple(stereo.CAMERAS),'Changed order')
        records = []
        for j,token in enumerate(info['tokens']):
            r = raw.frame(token)
            np.testing.assert_array_equal(r['K'].astype('f'),info['K'][j])
            np.testing.assert_allclose(r['s2e'],info['lidar'][j],rtol=1.e-5,atol=1.e-5)
            require(np.array_equal(r['hw'],dataset._size[j]) and
                    tuple(r['paths'][:6])==tuple(dataset._images[j]),'Image source mismatch')
            records.append({k:r[k] for k in ('K','static','world')})
        result[name] = records
    return result


def window(scenes,j,repeat=False):
    ids = (j,j,j) if repeat else stereo.history_indices(scenes,j)
    if (len(ids)!=3 or ids[0]!=j or any(not (max(0,j-2)<=k<=j) or scenes[k]!=scenes[j] for k in ids)):
        raise ValueError('Noncausal or cross-scene window')
    return ids


class Ring:
    """Cache only the last two camera features. Never carry a volume across scenes."""
    def __init__(self,model,scenes,rgb,raw,clock='public',repeat=False):
        self.model,self.scenes,self.images,self.raw = model,scenes,rgb,raw
        self.cache,self.clock,self.repeat = {},clock,repeat
        self.at = 0
        if len(rgb)!=len(scenes) or len(raw)!=len(scenes) or clock not in ('public','lidar'):
            raise ValueError('Unmatched M2 stream')

    def inputs(self,j):
        ids = window(self.scenes,j,self.repeat)
        return ids,[self.raw[k] for k in ids]

    @torch.inference_mode()
    def predict(self,j):
        if j!=self.at:
            raise ValueError('Need chronological frames')
        if not j or self.scenes[j]!=self.scenes[j-1]:
            self.cache.clear()
        ids,raw = self.inputs(j)
        self.cache[j] = self.model.encode(self.images[j])
        ans = self.model.decode([self.cache[k] for k in ids],raw,clock=self.clock)
        self.cache.pop(j-2,None)
        self.at += 1
        return ans

    @torch.inference_mode()
    def verify(self,j,prediction):
        ids,raw = self.inputs(j)
        direct = self.model([self.images[i] for i in ids],raw,clock=self.clock)
        diff = (direct-prediction).abs()
        changed = (direct.argmax(-1)!=prediction.argmax(-1)).float().mean()
        require(torch.isfinite(diff).all() and changed<=1.e-4 and diff.mean()<=1.e-4,
                'Direct and reused camera views disagree')
        return dict(index=j,sources=ids,max=float(diff.max()),mean=float(diff.mean()),changed=float(changed))


def timeline(split,model,raw,clock='public',repeat=False):
    return Ring(model,split.scenes,table.images(split.name),raw[split.name],clock=clock,repeat=repeat)
