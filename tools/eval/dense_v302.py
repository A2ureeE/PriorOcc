"""Parallel evaluation of a continuous camera function at all grid centers."""
from typing import NamedTuple
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from tools.eval import continuous_v301 as task


class Layout(NamedTuple):
    index: torch.Tensor
    ray: torch.Tensor
    coeff: torch.Tensor
    active: torch.Tensor
    depth_mass: torch.Tensor


def pack(sites):
    # Prepare all terms once, independently of the image classifier.
    w = sites.factor
    score = torch.cat([w[:,:,None],sites.features*w[:,:,None]],2)
    dx,dy = sites.features[:,:,5:].unbind(-1)
    area = ((1.-dx.abs())*(1.-dy.abs())).clamp_min(0.)
    score_tail = .5*(1.-sites.features[:,:,0])
    raw = (area*score_tail*(w>0.)).sum(1)
    mass = w.new_zeros(sites.total).index_add_(0,sites.cell,raw)
    active = w.new_zeros(sites.total).index_add_(0,sites.cell,w.sum(1))>0.
    return Layout(sites.cell.int(),sites.ray.int().contiguous(),score.contiguous(),active,mass/(1.+mass))


@triton.jit
def _read(Q,Site,Ray,Coeff,Out,n,B:tl.constexpr):
    row = tl.program_id(0)*B+tl.arange(0,B)
    c = tl.arange(0,32)
    pos = tl.load(Site+row,row<n,0)
    output = tl.zeros((B,32),dtype=tl.float32)
    for j in tl.static_range(4):
        point = row*4+j
        ray = tl.load(Ray+point,row<n,0)
        for k in tl.static_range(8):
            w = tl.load(Coeff+point*8+k,row<n,0.).to(tl.float32)
            val = tl.load(Q+ray[:,None]*136+k*17+c[None,:],c[None,:]<17,0.).to(tl.float32)
            output = output+val*w[:,None]
    tl.atomic_add(Out+pos[:,None]*17+c[None,:],output,(row[:,None]<n)&(c[None,:]<17),sem='relaxed')


def logits(values,layout):
    if (values.shape!=(4224,8,17) or not values.is_cuda or not values.is_contiguous()
            or values.dtype!=torch.float32 or layout.coeff.shape!=(len(layout.index),4,8)
            or layout.coeff.dtype!=torch.float32 or layout.ray.shape!=(len(layout.index),4)
            or layout.index.dtype!=torch.int32 or layout.ray.dtype!=torch.int32):
        raise ValueError('Unregistered class or projection tensors')
    scores = values.new_zeros((len(layout.active),17))
    if len(layout.index):
        _read[(triton.cdiv(len(layout.index),16),)](
            values,layout.index,layout.ray,layout.coeff,scores,len(layout.index),16,num_warps=4)
    return scores


def variables(student,image,direction,mode='normal'):
    if mode=='old':
        out = task.old_image(student,image,direction)
        return F.pad(out,(0,0,0,2)).contiguous()
    raw = student(image,direction,'image' if mode=='image' else 'normal')
    if mode=='remove' or student.kind=='range':
        raw = torch.cat([raw[:,:6],torch.zeros_like(raw[:,6:])],1)
    elif mode=='flip':
        raw = torch.cat([raw[:,:6],-raw[:,6:]],1)
    elif student.kind=='flat' or mode=='fixed':
        raw = torch.cat([raw[:,:1],torch.zeros_like(raw[:,1:])],1)
    return raw.contiguous()


def evidence(logits,amount):
    if logits.shape!=(len(amount),17):
        raise ValueError('Unmatched site budget')
    value = (logits.softmax(1)*amount[:,None]).sqrt()
    return F.pad(value,(0,3)).half().contiguous()


def validate(layout,sites,values):
    # Use the ordinary torch implementation on selected sites only. Their
    # identity here does not depend on observations, labels or visibility.
    keep = sites.cell%97==0
    where = sites.cell[keep]
    sampled = task.Points(where//97,sites.ray[keep],sites.factor[keep],sites.features[keep],
                          (sites.total+96)//97)
    full = logits(values,layout)
    need = task.predict(values,sampled,'offset')
    torch.testing.assert_close(full[::97],need,rtol=5.e-5,atol=3.e-5)
    if (full[~layout.active].count_nonzero() or not torch.isfinite(full).all()
            or layout.depth_mass.min()<0. or layout.depth_mass.max()>1.):
        raise ValueError('Invalid spatial evidence')
    return float((full[::97]-need).abs().max())
