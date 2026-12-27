"""Read raw nuScenes images into causal three-observation PriorOcc clips.

The indexed sensor records are shared with the verified data adapter. We
use its calibration and scene split, not its legacy RGB resampling or LiDAR
reader. Only the target reader opens Occ3D annotations.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from tools.eval import windows_v173 as source

CAMERAS = source.CAMERAS
NATIVE = 200*200*16
DRAW = (2048,512,512,512,512)


def raster(path):
    with Image.open(path) as image:
        if image.size!=(1600,900) or image.mode!='RGB':
            raise ValueError(f'Expected a nuScenes camera raster: {path}')
        interpolation = getattr(Image,'Resampling',Image).BICUBIC
        return np.asarray(image.resize((704,396),interpolation).crop((0,140,704,396)),dtype=np.uint8)


class Frame(NamedTuple):
    rgb: torch.Tensor
    k: torch.Tensor
    extrinsics: torch.Tensor
    motion: torch.Tensor
    gaps: torch.Tensor


class Clip(NamedTuple):
    index: int
    inputs: Frame
    points: torch.Tensor
    labels: torch.Tensor


def history(motion,gaps):
    """Start the truncated clip from empty history, even in the middle of a scene."""
    if (motion.shape!=(3,2,4,4) or gaps.shape!=(3,2)
            or min(gaps[1,-1],gaps[2,0],gaps[2,1])<=0.
            or not np.allclose(motion[1,1],motion[2,0],rtol=0.,atol=1.e-5)
            or abs(gaps[1,1]-gaps[2,0])>1.e-6):
        raise ValueError('Three consecutive sensor observations are required')
    delta,dt = motion.copy(),gaps.copy()
    delta[0] = np.eye(4)
    delta[1,0] = np.eye(4)
    dt[0] = 0.
    dt[1,0] = 0.
    return delta,dt


def training_points(read,frame,seed):
    rng = np.random.default_rng(np.random.SeedSequence([299,seed,frame]))
    rows,values = [],[]
    for h,n in enumerate(DRAW):
        gt,visible = read(frame+h)
        ids = np.flatnonzero((visible & (gt<18)).reshape(-1))
        if ids.size<n:
            raise ValueError(f'Insufficient labeled voxels at frame {frame+h}')
        selected = ids[rng.choice(ids.size,n,replace=False)]
        rows.append(selected+h*NATIVE)
        values.append(gt.reshape(-1)[selected])
    return torch.from_numpy(np.concatenate(rows)),torch.from_numpy(np.concatenate(values).astype('i8'))


class Frames:
    def __init__(self,ds,table):
        self.identity = ds.identity
        self.split = ds.split
        self.tokens = tuple(row['token'] for row in ds.infos)
        self.scenes = tuple(row['scene_name'] for row in ds.infos)
        self.anchors = tuple(i for i in range(len(ds.infos))
                             if i>=2 and i+4<len(ds.infos) and len(set(self.scenes[i-2:i+5]))==1)
        expected = tuple(i for i,flag in zip(ds.indices,ds.valid) if flag[1])
        if self.anchors!=expected:
            raise ValueError('Motion windows disagree with the checked timeline')
        self.paths = tuple(tuple(row) for row in ds._images)
        self.targets = tuple(Path(row['occ_path'])/'labels.npz' for row in ds.infos)
        self.k = np.asarray([[table.calibration[table.shots[token][name].calibration]['camera_intrinsic']
                              for name in CAMERAS] for token in self.tokens],dtype='f')
        self.extrinsics = ds._s2e
        self.motion = ds._motion
        self.gaps = ds._gaps
        if ds.training:
            np.testing.assert_array_equal(self.k,ds._raw_k)

    def rgb(self,j):
        return np.stack([raster(p) for p in self.paths[j]])

    def read(self,j):
        return source.read_target(self.targets[j])

    def current(self,j):
        if j<0 or j>=len(self.tokens):
            raise IndexError(j)
        return Frame(*(torch.from_numpy(x) for x in (
            self.rgb(j), self.k[j], self.extrinsics[j], self.motion[j], self.gaps[j])))


def splits(root,version):
    root = Path(root).resolve()
    table = source.raw.read_index(root,version)
    a,b = (Frames(source.StudentWindows(root,version,name,table),table) for name in ('train','val'))
    if set(a.scenes)&set(b.scenes) or set(a.tokens)&set(b.tokens):
        raise ValueError('Shared training and validation scene')
    return a,b


class Clips(Dataset):
    """Indices are (epoch, anchor number), so prefetch cannot change supervision."""
    def __init__(self,data,seed=0):
        if data.split!='train' or seed<0:
            raise ValueError('Use the training split and a nonnegative seed')
        self.data,self.seed = data,seed

    def __len__(self):
        return len(self.data.anchors)

    def __getitem__(self,key):
        epoch,index = key
        if epoch<0 or not 0<=index<len(self):
            raise IndexError(key)
        ds = self.data
        j = ds.anchors[index]
        s = slice(j-2,j+1)
        d,t = history(ds.motion[s],ds.gaps[s])
        images = np.stack([ds.rgb(i) for i in range(j-2,j+1)])
        inputs = Frame(*(torch.from_numpy(x) for x in (images,ds.k[s],ds.extrinsics[s],d,t)))
        return Clip(j,inputs,*training_points(ds.read,j,self.seed+epoch))


def order(length,batch,epochs,seed,completed=0):
    if min(length,batch,epochs)<1 or min(completed,seed)<0:
        raise ValueError('Invalid sampling budget')
    per_epoch = (length+batch-1)//batch
    if completed>per_epoch*epochs:
        raise ValueError('Checkpoint beyond requested training budget')
    for epoch in range(completed//per_epoch,epochs):
        rng = np.random.default_rng(np.random.SeedSequence([327,seed,epoch]))
        ids = rng.permutation(length).tolist()
        for start in range(0,length,batch):
            if epoch*per_epoch+start//batch>=completed:
                yield [(epoch,i) for i in ids[start:start+batch]]
