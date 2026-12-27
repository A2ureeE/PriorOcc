"""Shared trainable 3D and 4D model parameters, without the experiment archive."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .camera import Camera, Observation


class Time(nn.Module):
    """A single readout from the two observed origins in two coordinate systems."""
    def __init__(self):
        super().__init__()
        self.register_buffer('groups', torch.tensor([0,0,2,1,1,1,2,2,0,1,1,0,0,0,0,0,0,3]))
        self.routes = nn.Parameter(torch.zeros(5, 4))
        self.bias = nn.Parameter(torch.zeros(18))
        self.agreement = nn.Parameter(torch.zeros(5, 2, 4))
        self.direction = nn.Parameter(torch.zeros(5, 2, 4))
        self.occupancy = nn.ParameterDict({
            'routes': nn.Parameter(torch.zeros(5, 4)),
            'bias': nn.Parameter(torch.zeros(18)),
        })

    def tables(self):
        """Expand shared coefficients for efficient lookup, keeping the training graph."""
        w = self.routes.softmax(1)
        b = self.bias.exp().expand(5, -1)
        m = self.agreement.index_select(-1, self.groups).flatten(1)
        s = self.direction.index_select(-1, self.groups).flatten(1)
        main = torch.cat((w, m, b, s), 1)
        z = torch.zeros_like(m)
        occ = self.occupancy
        occupied = torch.cat((occ['routes'].softmax(1), z, occ['bias'].exp().expand(5, -1), z), 1)
        return main, 2, occupied

    def forward(self, votes, steps):
        """Continuous class and occupancy scores. Missing world paths carry zero mass."""
        if votes.shape != (len(steps), 4, 18) or steps.ndim != 1 or steps.dtype != torch.long:
            raise ValueError('Expected one time selector and four class votes per sampled site')
        data = votes.float()
        a, b, u, d = (data / data.sum(-1, keepdim=True).clamp_min(1.e-15)).unbind(1)
        params, _, base = self.tables()
        c, r = params.index_select(0, steps), base.index_select(0, steps)
        def adjust(p, q, weights, magnitude, sign):
            valid = (p.sum(1) > 0.) & (q.sum(1) > 0.)
            change = (p - q) * valid[:, None]
            return (p*weights[:, :1] + q*weights[:, 1:]) * (magnitude*change.abs() + sign*change).exp()
        world = adjust(a, b, c[:, :2], c[:, 4:22], c[:, 58:76])
        local = adjust(u, d, c[:, 2:4], c[:, 22:40], c[:, 76:])
        semantic = (world + local) * c[:, 40:58]
        joint = (a*r[:, :1] + b*r[:, 1:2] + u*r[:, 2:3] + d*r[:, 3:4]) * r[:, 40:58]
        return semantic[:, :17], joint


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


class Network(nn.Module):
    """Trainable image, geometry, semantic and time parameters for a single replica.

    Correspondence search is discrete. Four previously fitted continuation
    coefficients stay frozen during spatial fine tuning.
    """
    def __init__(self, replay=True):
        super().__init__()
        self.body = Camera(replay=replay)
        self.observation = Observation()
        self.clock = Time()
        self.register_buffer('motion', torch.zeros(4, dtype=torch.float64))

    def forward(self, rgb, k, transforms):
        return self.body(rgb, k, transforms)

    def additional(self):
        state = {'motion': self.motion}
        for key, param in self.named_parameters():
            if not key.startswith('body.') or key.startswith('body.projection.'):
                state[key] = param
        return state

    def load_bundle(self, source, folder, seed=0):
        if seed not in (0, 1):
            raise ValueError('Expected one of the two fitted replicas')
        folder = Path(folder)
        record = json.loads((folder/'record.json').read_text())
        path = folder/f'model{seed}.npz'
        if (record['format'] != 'priorocc31' or digest(source) != record['source']
                or digest(path) != record['outputs'][str(seed)]):
            raise ValueError('PriorOcc bundle or external M1 checkpoint has changed')
        self.body.load_m1(source)
        new = self.additional()
        with np.load(path, allow_pickle=False) as f, torch.no_grad():
            if set(f.files) != set(new):
                raise ValueError('Unexpected payload')
            for k, p in new.items():
                x = torch.from_numpy(f[k])
                if x.shape != p.shape or x.dtype != p.dtype or not x.isfinite().all():
                    raise ValueError('Invalid tensor ' + k)
                p.copy_(x)
        return self
