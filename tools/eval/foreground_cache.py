"""Compact train-only supervision for 16x16 RGB cells.

For p movable and n static pixels with p+n<=256 encode (p+n,p) in
triangular order. The remaining pixels are ignored (sky or rail). One
unsigned 16-bit integer per cell suffices without rounding 256 down to 255.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

CAMERAS = ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT')
SHAPE = (6,16,44)
ROW = np.dtype([('token','S32'),('fg_v1','<u2',SHAPE)])
START = np.arange(258,dtype=np.int64)
START = START*(START+1)//2
TOTAL = np.repeat(np.arange(257,dtype=np.int16),np.arange(1,258))
YES = np.arange(START[-1])-START[TOTAL]
DECODE = np.stack((YES,TOTAL-YES),1).astype(np.int16)


def encode(pos,neg):
    p,n = np.asarray(pos),np.asarray(neg)
    if (p.shape!=n.shape or p.dtype.kind not in 'iu' or n.dtype.kind not in 'iu' or
            (p<0).any() or (n<0).any() or (p>256).any() or (n>256).any()):
        raise ValueError('Expected non-negative integer pixel counts')
    used = p.astype(np.int64)+n.astype(np.int64)
    if (used>256).any():
        raise ValueError('Teacher mass exceeds the image cell')
    return (START[used]+p.astype(np.int64)).astype('<u2')


def compact(hard):
    from tools.eval.city_supervision import CITY_STATIC, CITY_MOVABLE
    if hard.shape!=(6,19,32,88) or hard.dtype!=torch.uint8 or (hard.sum(1)!=64).any():
        raise ValueError('Invalid teacher histogram')
    # 2x2 subcells of 8x8 pixel counts per cell.
    def counts(ids):
        x = hard[:,ids].sum(1).reshape(6,16,2,44,2)
        return x.sum((2,4)).cpu().numpy()
    return encode(counts(CITY_MOVABLE),counts(CITY_STATIC))


def check_token(token):
    if not isinstance(token,str) or len(token)!=32 or any(x not in '0123456789abcdef' for x in token):
        raise ValueError('Expected a nuScenes sample token')


class ForegroundTable:
    def __init__(self,file,*,order=CAMERAS):
        self.path = Path(file)
        if tuple(order)!=CAMERAS:
            raise ValueError('Foreground camera order mismatch')
        self.rows = np.load(self.path,allow_pickle=False,mmap_mode='r')
        if self.rows.ndim!=1 or self.rows.dtype!=ROW or len(self.rows)==0:
            raise ValueError('Invalid foreground cache')
        self.index = {}
        for i,key in enumerate(self.rows['token']):
            token = key.decode('ascii')
            check_token(token)
            if token in self.index:
                raise ValueError('Duplicate teacher token')
            self.index[token] = i

    def __getstate__(self):
        return self.path

    def __setstate__(self,path):
        self.__init__(path)

    def __getitem__(self,token):
        if token not in self.index:
            raise ValueError('Missing current-frame teacher token')
        code = self.rows['fg_v1'][self.index[token]]
        if code.max()>=len(DECODE):
            raise ValueError('Invalid pixel code')
        return torch.from_numpy(DECODE[code]).permute(0,3,1,2).contiguous()


def create(file,items):
    """Write a fresh file only. items maps camera-aligned frame tokens to counts."""
    for token in items:
        check_token(token)
    if not items:
        raise ValueError('Empty teacher split')
    rows = np.empty(len(items),dtype=ROW)
    for i,(token,hard) in enumerate(items.items()):
        rows[i] = (token.encode('ascii'),compact(hard))
    with Path(file).open('xb') as f:
        np.save(f,rows,allow_pickle=False)
    return ForegroundTable(file)


def run(args):
    from tools.eval import city_supervision as cs, eval_real_nuscenes_v7 as bench
    from tools.eval.eval_real_nuscenes_mini import CAM_ORDER
    if args.report.exists() or args.out.exists():
        raise FileExistsError('Choose unused foreground targets and report')
    if tuple(CAM_ORDER)!=CAMERAS:
        raise ValueError('Source view order mismatch')
    pack = bench.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,val = bench.scene_split(pack['scenes'],5)
    data,digest = cs.load(args.source,train,pack['gt_paths'])
    token = lambda i:Path(pack['gt_paths'][i]).parent.name
    hard = {token(i):data[i][0] for i in train}
    if len(hard)!=len(train) or set(hard)&{token(i) for i in val}:
        raise ValueError('Duplicate or held-out training token')
    table = create(args.out,hard)
    for key,value in hard.items():
        q = cs.distribution(value)
        full = torch.stack([q[:,idx].sum(1) for idx in (cs.CITY_MOVABLE,cs.CITY_STATIC)],1)
        torch.testing.assert_close(table[key].float()/256.,full,rtol=0.,atol=0.)
    report = dict(train_frames=len(train),views=CAMERAS,verified_cells=len(train)*int(np.prod(SHAPE)),
                  source_sha256=digest,archive_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                  bytes=args.out.stat().st_size,source_bytes=args.source.stat().st_size,
                  bytes_per_frame=ROW.itemsize,batch4_bytes=4*ROW.itemsize,
                  decoded_batch4_bytes=4*int(np.prod(SHAPE))*2*2,exact_matches=True,
                  scope='Frozen 19-way training cache to foreground/background counts. No test observations.')
    with args.report.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('work_dirs/v106_teacher.pt'))
    p.add_argument('--out',type=Path,default=Path('work_dirs/v121_foreground.npy'))
    p.add_argument('--report',type=Path,default=Path('experiment_reports/v121_packing.json'))
    run(p.parse_args())
