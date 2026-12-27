"""One gather kernel per observed source. No dense motion canvas or atomics."""
from typing import NamedTuple
import torch
import triton
import triton.language as tl
from tools.eval import compact_v293 as spatial


class Update(NamedTuple):
    field: torch.Tensor
    lookup: torch.Tensor


@triton.jit
def _probability(P,site,z,c):
    where = site*288+z[:,None]*18+c[None,:]
    val = tl.load(P+where,c[None,:]<18,0.).to(tl.float32)
    return val/tl.maximum(tl.sum(val,1)[:,None],1.e-15)


@triton.jit
def _gather(P,H,E,Out,Lookup):
    row = tl.program_id(0)
    target = tl.load(H+4*row)
    head = tl.load(H+4*row+1)
    leave = tl.load(H+4*row+2).to(tl.float32,bitcast=True)
    z = tl.arange(0,16)
    c = tl.arange(0,32)
    mobile = ((c>=2)&(c<=7))|(c==9)|(c==10)
    base = _probability(P,target%40000,z,c)
    total = tl.zeros((16,32),tl.float32)
    while head>=0:
        node = E+head*4
        origin = tl.load(node)
        a = tl.load(node+1).to(tl.float32,bitcast=True)
        r = tl.load(node+2).to(tl.float32,bitcast=True)
        total += (_probability(P,origin,z,c)*r)*a
        head = tl.load(node+3)
    incoming = tl.where(mobile[None,:],total,0.)
    take = tl.where(mobile[None,:],base*leave,0.)
    rest = tl.where(mobile[None,:],0.,base)
    free = tl.sum(rest,1)
    room = free+tl.sum(take,1)
    demand = tl.sum(incoming,1)
    accepted = tl.minimum(room,demand)
    bg = rest/tl.maximum(free[:,None],1.e-15)
    bg = tl.where((free[:,None]==0)&(c[None,:]==17),1.,bg)
    transported = (base-take)+incoming*(accepted/tl.maximum(demand,1.e-15))[:,None]
    result = tl.where(mobile[None,:],transported,bg*(room-accepted)[:,None])
    tl.store(Out+row*288+z[:,None]*18+c[None,:],result,c[None,:]<18)
    tl.store(Lookup+target,row)


def transfer(volume,track,past=False):
    if (volume.shape!=(200,200,16,18) or not volume.is_cuda or volume.dtype!=torch.float16
            or not volume.is_contiguous()):
        raise ValueError('Need one contiguous XYZ class posterior')
    plan = spatial.prepare(track,past)
    lookup = volume.new_full((plan.steps,40000),-1,dtype=torch.int32)
    field = volume.new_empty((plan.rows,16,18))
    if plan.rows:
        data = torch.from_numpy(plan.words).to(volume.device,non_blocking=True)
        _gather[(plan.rows,)](volume,data,data[plan.rows:],field,lookup,num_warps=4,enable_fp_fusion=False)
    return Update(field,lookup)
