"""Keep RGB area, camera rays and training range returns on the same sampling grid."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch

from tools.eval import rgb_archive as ar

# Original and two vertical placements of an aspect-preserving raster. The
# two bottom variants separate aspect/crop from the interpolation kernel.
GRIDS = dict(stretch=(256,0,'linear'),center=(396,70,'linear'),
             bottom=(396,140,'linear'),cubic=(396,140,'cubic'))
CACHE = Path('work_dirs/v196_inputs')
POLICIES = dict(original=('stretch',False),swapped=('stretch',True),
                bottom_rgb=('bottom',False),bottom_bgr=('bottom',True),
                center_rgb=('center',False),center_bgr=('center',True),
                cubic_rgb=('cubic',False),cubic_bgr=('cubic',True))


def ensure(ok,message):
    if not ok:
        raise ValueError(message)


def render(rgb,grid):
    height,top,sampling = GRIDS[grid]
    if rgb.size!=(1600,900) or rgb.mode!='RGB':
        raise ValueError('Expected a nuScenes 1600 by 900 RGB frame')
    im = rgb.resize((704,height),Image.BICUBIC if sampling=='cubic' else Image.BILINEAR)
    return np.asarray(im.crop((0,top,704,top+256)),np.uint8)


def intrinsic(k,grid):
    """Transform a current, full-image, 704 by 256 centre-corrected intrinsic."""
    if k.shape[-2:]!=(3,3) or not np.isfinite(k).all():
        raise ValueError('Malformed full-grid calibration')
    height,top,_ = GRIDS[grid]
    z = k.copy()
    if grid!='stretch':
        z[...,1,:] *= height/256.
        z[...,1,2] += .5*(height/256.-1)-top
    return z


def returns(points,pose,extrinsics,raw,grid):
    """Bin the nearest valid camera-Z directly from the original 3D points."""
    if (points.ndim!=2 or points.shape[1]!=3 or pose.shape!=(4,4)
            or extrinsics.shape!=(6,4,4) or raw.shape!=(6,3,3)):
        raise ValueError('Invalid input for depth projection')
    height,top,_ = GRIDS[grid]
    homo = np.concatenate((points,np.ones((len(points),1),np.float32)),1)
    ego = ar.adapter._transform(pose,homo.T)
    bins = np.full((6,16,44),np.inf,np.float32)
    for dst,m,k in zip(bins,extrinsics,raw):
        xyz = ar.adapter._transform(np.linalg.inv(m),ego).T[:,:3]
        x,y,z = xyz[(xyz[:,2]>=1.)&(xyz[:,2]<45.)].T
        u = (k[0,0]*x/z+k[0,2]+.5)*(704/1600)
        v = (k[1,1]*y/z+k[1,2]+.5)*(height/900)-top
        ix,iy = np.floor(u/16).astype(np.int32),np.floor(v/16).astype(np.int32)
        ok = (ix>=0)&(ix<44)&(iy>=0)&(iy<16)
        np.minimum.at(dst,(iy[ok],ix[ok]),z[ok])
    bins[~np.isfinite(bins)] = 0.
    return bins


def read_meta(root=CACHE):
    data = json.loads((root/'inputs.json').read_text())
    ensure(data['format']=='v196.1' and data['grids']=={k:list(v) for k,v in GRIDS.items()}
           and data['archive']==ar.digest(ar.MANIFEST) and data['camera']==ar.digest(Path(__file__)),
           'Sampling metadata changed')
    return data


class Windows(ar.Windows):
    """Replace pixels and K consistently, plus training-only camera-Z supervision.

    Current and previous always use the same grid. Every other field, including
    historical availability and all five scoring masks, comes from the original.
    """
    def __init__(self,pack,split,mode,*,root=CACHE,verify=True):
        if mode not in POLICIES or split not in ('train','test'):
            raise ValueError('Unknown input arm')
        grid,self.reverse = POLICIES[mode]
        self.policy = mode
        meta = read_meta(root)
        rec = meta[split]
        self.input_sha = ar.digest(root/'inputs.json')
        self.grid = grid
        super().__init__(pack,split,verify=verify)
        lookup = {k:i for i,k in enumerate(rec['tokens'])}
        n = len(rec['tokens'])
        ensure(len(lookup)==n and tuple(self.rows[i]['token'] for i in self.ids)==tuple(rec['anchors'])
               and (split=='train' or not any(k.startswith('range_') for k in rec['hashes'])),
               'Input identity or evaluation isolation failed')
        if grid=='stretch':
            return
        def load(kind,shape,dtype):
            key = kind+'_'+grid
            file = root/(split+'_'+key+'.npy')
            if verify:
                ensure(ar.digest(file)==rec['hashes'][key],'Image or range file changed')
            array = np.load(file,mmap_mode='c',allow_pickle=False)
            ensure(array.dtype==dtype and array.shape==shape,'Unexpected raster layout')
            return torch.from_numpy(array)
        rgb = load('image',(n,6,256,704,3),np.uint8)
        depth = load('range',(len(self.ids),6,16,44),np.float32) if split=='train' else None
        for j,i in enumerate(self.ids):
            row = self.rows[i]
            t = lookup[row['token']]
            warm = bool(row['image_valid'][0])
            if warm:
                ensure(t>0 and rec['scenes'][t]==rec['scenes'][t-1] and
                       Path(pack['gt_paths'][i-1]).parent.name==rec['tokens'][t-1],
                       'Cross-scene or time gap')
                row['rgb'] = rgb[t-1:t+1]
            else:
                ensure(t==0 or rec['scenes'][t]!=rec['scenes'][t-1],'Spurious reset')
                row['rgb'] = torch.stack((torch.zeros_like(rgb[t]),rgb[t]))
            k = intrinsic(row['K'].numpy(),grid)
            if not warm:
                k[0] = np.eye(3,dtype=k.dtype)
            row['K'] = torch.from_numpy(k)
            if split=='train':
                self.depth[row['token']] = row,depth[j]

    def batch(self,ids):
        data = super().batch(ids)
        if self.reverse:
            data['rgb'] = data['rgb'].flip(-1)
        return data
