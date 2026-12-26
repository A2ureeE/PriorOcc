"""Factorized updates to a frozen four-path posterior in the anchor's XY grid.

Class and height log multipliers are predicted in a single image-space pass
over BEV. Only the readout evaluates their sum at a target (time, x, y, z).
"""
import torch
from torch import nn


MODES = ('pillar_bias', 'pillar_point', 'pillar_space', 'pillar_time')
# Identical pillar_time weights and inference, alternate training objectives.
MARGIN_MODES = ('pillar_margin','pillar_detached')
INTERVENTIONS = ('pillar_blank', 'pillar_dual_mask', 'pillar_bias_mask')
CHANNELS = 65
WIDTH = 33  # one value per nonfree class and per free-space height


def summary(prob):
    """XYZC -> XY features. Keep the car, person and free height profiles."""
    if prob.shape[-2:] != (16,18):
        raise ValueError('Expected 16 heights and 18 classes')
    return torch.cat((prob[...,:17].amax(-2),prob[...,4],prob[...,7],prob[...,17]),-1)


def features(obs, previous_index, first=False):
    """Represent the observed change in current coordinates. Out of grid is neutral."""
    old, now = obs[:2]
    current = summary(now)
    if first:
        difference = torch.zeros_like(current)
    else:
        index = previous_index.reshape(current.shape[:-1]).long()
        if current.ndim == 3:
            before = summary(old).reshape(-1,CHANNELS)[index.clamp_min(0)]
        elif current.ndim == 4:
            b = len(current)
            row = torch.arange(b,device=index.device)[:,None,None]
            before = summary(old).reshape(b,-1,CHANNELS)[row,index.clamp_min(0)]
        else:
            raise ValueError('Expected XYZC or BXYZC inputs')
        difference = torch.where((index>=0)[...,None],before-current,0.)
    return torch.cat((current,difference),-1)


class Update(nn.Module):
    def __init__(self, mode, width=32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        if mode=='pillar_bias':
            self.shift = nn.Parameter(torch.zeros(5,WIDTH))
            return
        # Always keep the same layout in the spatial and temporal controls.
        stages = [nn.Conv2d(2*CHANNELS,width,1,bias=False),nn.BatchNorm2d(width),nn.SiLU()]
        for dilation in (1,2,4):
            size = 1 if mode=='pillar_point' else 3
            stages.extend([nn.Conv2d(width,width,size,dilation=dilation,padding=(size//2)*dilation,
                                     groups=width,bias=False),
                           nn.BatchNorm2d(width),nn.SiLU(),
                           nn.Conv2d(width,width,1,bias=False),nn.BatchNorm2d(width),nn.SiLU()])
        final = nn.Conv2d(width,5*WIDTH,1)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.head = nn.Sequential(*stages,final)

    def forward(self, x):
        b,n,m,_ = x.shape
        if self.mode=='pillar_bias':
            y = self.shift[None,None,None].expand(b,n,m,-1,-1)
        else:
            if self.mode != 'pillar_time':
                x = torch.cat((x[...,:CHANNELS],torch.zeros_like(x[...,CHANNELS:])), -1)
            y = self.head(x.permute(0,3,1,2).float()).permute(0,2,3,1)
            y = y.reshape(b,n,m,5,WIDTH)
        # Ratio one at initialization, finite even under mixed precision.
        return 4.*torch.tanh(y/4.)

    def record(self):
        return {k:t.detach().cpu().tolist() for k,t in self.state_dict().items()}

    @classmethod
    def restore(cls,mode,record):
        m = cls(mode)
        expected = m.state_dict()
        if set(record)!=set(expected):
            raise ValueError('Update weights mismatch')
        m.load_state_dict({k:torch.as_tensor(v,dtype=expected[k].dtype) for k,v in record.items()})
        return m


def select(delta,source,height):
    """Gather only sampled sites. Out-of-domain forecasts retain the path prior."""
    b,n,m,k,r = delta.shape
    index = source.long()
    row = torch.arange(b,device=index.device)[:,None,None]
    step = torch.arange(k,device=index.device)[None,:,None]
    val = delta.reshape(b,n*m,k,r)[row,index.clamp_min(0),step].float()
    free = val[...,17:].gather(-1,height.long().unsqueeze(-1))
    return torch.cat((val[...,:17],free),-1)*(index>=0)[...,None]
