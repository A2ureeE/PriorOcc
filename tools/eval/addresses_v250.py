"""Check camera-to-voxel rounding on real projected sites."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import torch
import triton
import triton.language as tl
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v250 as use


@triton.jit
def _addresses(X,A,B,N:tl.constexpr):
    i = tl.program_id(0)*256+tl.arange(0,256)
    x = tl.load(X+i,i<N,0.)
    u = x+tl.where(i%3==2,1.,40.)
    tl.store(A+i,tl.floor(tl.div_rn(u,.4)).to(tl.int32),i<N)
    tl.store(B+i,tl.floor(u*2.5).to(tl.int32),i<N)


def errors(xyz):
    z = ((xyz-xyz.new_tensor([-40.,-40.,-1.]))/.4).floor().int()
    a,b = torch.empty_like(z),torch.empty_like(z)
    _addresses[(triton.cdiv(z.numel(),256),)](xyz,a,b,z.numel())
    cells = torch.tensor([200,200,16],device=z.device)
    inside = ((z>=0)&(z<cells)).all(-1)
    def count(sample):
        ok = ((sample>=0)&(sample<cells)).all(-1)
        same = ((sample//2)==(z//2)).all(-1)
        return int((~same&(ok|inside)).sum()+(ok!=inside).sum())
    return count(a),count(b)


def main(args):
    train,_ = use.f.labels.open_train()
    coords = set()
    for j in sorted(train.anchors)[::11]:
        _,k,e = use.c.frame(train,j)
        xyz = use.t.space.frustum(k,e)
        coords.add(errors(xyz))
        print(j,errors(xyz))
    if args.all:
        for j in range(len(train.ids)):
            _,k,e = use.c.frame(train,j)
            coords.add(errors(use.t.space.frustum(k,e)))
    print('intervals',sorted(coords))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--all',action='store_true')
    main(p.parse_args())
