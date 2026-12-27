"""Retain sparse, class-resolved height evidence until the two occupancy decisions."""
import torch
from torch import nn
import torch.nn.functional as F

MODES = {'joint_z':1, 'coarse_z':4, 'product_z':16}
PIXELS = 6*16*44


def replace_coupling(joint,mode):
    """Keep both class and height margins, optionally within each of four bands."""
    if mode not in MODES or joint.ndim!=3 or joint.shape[1:]!=(16,17):
        raise ValueError('Expected a 16 by 17 height table')
    width = MODES[mode]
    if width==1:
        return joint
    group = joint.view(len(joint),16//width,width,17)
    by_z = group.sum(-1,keepdim=True)
    by_c = group.sum(-2,keepdim=True)
    return (by_z*(by_c/by_c.sum(-1,keepdim=True).clamp_min(1.e-20))).view_as(joint)


def sparse_evidence(q,mass,pixels,count,xyz):
    """Pillar keys are flattened B,Y,X to match the decoder's contiguous storage."""
    if (count%PIXELS or count<=0 or q.shape!=(len(mass),17) or mass.ndim!=1 or
            xyz.shape!=(len(mass),3) or pixels.shape!=mass.shape):
        raise ValueError('Expected aligned camera grid observations')
    with torch.no_grad():
        # lift_compact_v7 has already filtered the exact same grid bounds.
        x,y = ((xyz[:,:2]+40.)/.4).floor().long().unbind(1)
        z = ((xyz[:,2]+1.)/.4).floor().long().clamp(0,15)
        key = (pixels//PIXELS*200+y)*200+x
        ids,inverse = torch.unique(key,sorted=True,return_inverse=True)
    p = mass[:,None]*q
    bucket = p.new_zeros((len(ids)*16,17))
    bucket.index_add_(0,inverse*16+z,p)
    return ids,bucket.view(len(ids),16,17)


class Sites:
    """Lives for exactly one frame. The original compact inputs remain unchanged."""
    def __init__(self):
        self.data = None

    def at_sites(self,q,mass,pixels,count,bins,xyz):
        if self.data is not None or bins.shape!=mass.shape:
            raise ValueError('Expected a fresh aligned lift')
        self.data = sparse_evidence(q,mass,pixels,count,xyz)
        return q


class HeightReadout(nn.Module):
    """One categorical and one occupancy filter per class, shared across heights."""
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(17,2,9))
        src = torch.arange(16)
        lag = src[None,:]-src[:,None]
        self.register_buffer('index',torch.where(lag.abs()<=4,lag+4,9),persistent=False)

    def offsets(self,joint,mode):
        # A single normalization per column preserves BOTH margins up to the filter.
        # Elementwise log or clipping would change the controls' class budgets.
        x = replace_coupling(4*joint/(.25+joint.sum((1,2),keepdim=True)),mode)
        # [class,source,target,decision], positive lag moves evidence up.
        weights = F.pad(self.kernel,(0,1))[:,:,self.index].permute(0,2,3,1)
        z = torch.bmm(x.permute(2,0,1),weights.reshape(17,16,32))
        z = z.view(17,len(x),16,2).permute(1,2,0,3)
        return z[...,0],z[...,1].sum(2,keepdim=True)

    def forward(self,raw,sites,mode):
        if raw.ndim!=5 or raw.shape[1:]!=(200,200,16,18) or mode not in MODES:
            raise ValueError('Expected factorized XYZ logits and a known height policy')
        if sites.data is None:
            return raw + self.kernel.sum()*0.
        ids,joint = sites.data
        delta,free = self.offsets(joint,mode)
        flat = raw.transpose(1,2).reshape(-1,16,18)
        original = flat.index_select(0,ids)
        classes = original[...,:17]
        # Recenter the change so a zero filter is bit-for-bit neutral, even on CPU.
        changed = classes+delta
        normalizer = changed.logsumexp(-1,keepdim=True)-classes.logsumexp(-1,keepdim=True)
        touched = torch.cat((changed-normalizer,original[...,17:]+free),-1)
        result = flat.index_copy(0,ids,touched)
        return result.view(len(raw),200,200,16,18).transpose(1,2)
