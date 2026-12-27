"""Six-view trainable PriorOcc camera stack. No dataset or teacher dependency."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models.resnet import BasicBlock, resnet50

from .projection import Projection, frustum


def normalize(rgb):
    """Byte RGB in sensor order. The M1 checkpoint consumes reversed channels."""
    if rgb.ndim != 5 or rgb.shape[1:] != (6, 256, 704, 3) or rgb.dtype != torch.uint8:
        raise ValueError('Expected batch x 6 x 256 x 704 x 3 byte RGB')
    x = rgb.flip(-1).flatten(0, 1).permute(0, 3, 1, 2).float()
    mean = x.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = x.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return (x - mean) / std


def run(fn, *values, replay):
    if replay and torch.is_grad_enabled():
        return checkpoint(fn, *values, use_reentrant=False, preserve_rng_state=False)
    return fn(*values)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        r = resnet50(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2 = r.layer1, r.layer2
        self.layer3, self.layer4 = r.layer3, r.layer4
        self.lat0 = nn.Conv2d(1024, 256, 1)
        self.lat1 = nn.Conv2d(2048, 256, 1)
        self.fpn0 = nn.Conv2d(256, 256, 3, padding=1)

    def forward(self, x, replay):
        for layer in (self.stem, self.layer1, self.layer2, self.layer3):
            x = run(layer, x, replay=replay)
        lateral = self.lat0(x)
        coarse = self.lat1(run(self.layer4, x, replay=replay))
        mix = lateral + F.interpolate(coarse, size=lateral.shape[-2:], mode='nearest')
        return self.fpn0(mix), mix


class Camera(nn.Module):
    """A single shared spatial path with the original 16-height expansion.

    Norm statistics stay frozen in train mode. Affine weights and all camera
    filters receive gradients. Replaying a stage never updates BN twice.
    """

    def __init__(self, replay=True):
        super().__init__()
        self.encoder = Encoder()
        self.depth = nn.Conv2d(256, 152, 1)
        self.projection = Projection()
        blocks = []
        for c in (64, 128, 256):
            down = nn.Conv2d(c, 2*c, 3, stride=2, padding=1)
            blocks.append(nn.Sequential(BasicBlock(c, 2*c, 2, down), BasicBlock(2*c, 2*c)))
        self.stages = nn.Sequential(*blocks)
        self.combine = nn.Sequential(nn.Conv2d(640, 512, 3, padding=1, bias=False), nn.BatchNorm2d(512),
                                     nn.ReLU(), nn.Conv2d(512, 512, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(512), nn.ReLU())
        self.upsample = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                                      nn.Conv2d(512, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256),
                                      nn.ReLU(), nn.Conv2d(256, 256, 1))
        self.final = nn.Conv2d(256, 256, 3, padding=1)
        self.head = nn.Sequential(nn.Linear(256, 512), nn.Softplus(), nn.Linear(512, 288))
        self.replay = replay
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for part in self.modules():
            if isinstance(part, nn.modules.batchnorm._BatchNorm):
                part.eval()
        return self

    def load_m1(self, path):
        """Load every M1 tensor once. Only the projection uses separate weights."""
        raw = torch.load(Path(path), map_location='cpu', weights_only=True)['state_dict']
        names = (('img_backbone.conv1.', 'encoder.stem.0.'),
                 ('img_backbone.bn1.', 'encoder.stem.1.'),
                 *((f'img_backbone.layer{i}.', f'encoder.layer{i}.') for i in range(1, 5)),
                 ('img_neck.lateral_convs.0.conv.', 'encoder.lat0.'),
                 ('img_neck.lateral_convs.1.conv.', 'encoder.lat1.'),
                 ('img_neck.fpn_convs.0.conv.', 'encoder.fpn0.'),
                 ('img_view_transformer.depth_net.', 'depth.'),
                 ('img_bev_encoder_backbone.layers.', 'stages.'),
                 ('img_bev_encoder_neck.conv.', 'combine.'),
                 ('img_bev_encoder_neck.up2.', 'upsample.'),
                 ('occ_head.final_conv.conv.', 'final.'),
                 ('occ_head.predicter.', 'head.'))
        new = {b + k[len(a):]: v for k, v in raw.items() for a, b in names if k.startswith(a)}
        wanted = {k for k in self.state_dict() if not k.startswith('projection.')}
        if len(new) != len(raw) or new.keys() != wanted:
            raise ValueError('The supplied checkpoint does not match the 256x704 M1 camera')
        self.load_state_dict({**self.state_dict(), **new}, strict=True)
        return self

    def spatial(self, bev):
        a = self.stages[0](bev)
        deep = self.stages[2](self.stages[1](a))
        mix = torch.cat([a, F.interpolate(deep, scale_factor=4, mode='bilinear', align_corners=True)], 1)
        up = self.upsample(self.combine(mix))
        hidden = self.final(up).relu().permute(0, 3, 2, 1)
        return self.head(hidden).reshape(len(up), 200, 200, 16, 18)

    def forward(self, rgb, intrinsics, transforms):
        if len(rgb) != len(intrinsics) or rgb.device != intrinsics.device:
            raise ValueError('Missing or unpaired images and calibration')
        xyz = frustum(intrinsics, transforms)
        y, features = self.encoder(normalize(rgb), self.replay)
        out = self.depth(y)
        p, visual = out[:, :88].float().softmax(1), out[:, 88:].float()
        grid, cue = run(self.projection, xyz, p, visual, features, replay=self.replay)
        return run(self.spatial, grid, replay=self.replay), cue


def compact(index):
    """Map XYZ indices to the 2 x 2 x 2 parent that holds the ray evidence."""
    return (index // 6400) * 800 + ((index // 16) % 200 // 2) * 8 + index % 16 // 2


class Observation(nn.Module):
    """Only the two active coefficient rows of the old 6 x 4 adjustment.

    The empty group has no semantic mass. It cannot affect any score.
    Keeping three prior groups therefore requires only six learned scalars.
    """
    def __init__(self):
        super().__init__()
        group = torch.tensor([0, 0, 2, 1, 1, 1, 2, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        self.register_buffer('group', group)
        self.register_buffer('role', F.one_hot(group, 3).float())
        self.weight = nn.Parameter(torch.zeros(2, 3))

    def forward(self, logits, hint):
        if logits.shape[-1] != 18 or hint.shape != (*logits.shape[:-1], 17):
            raise ValueError('Expected spatial logits and 17 class ray cues')
        with torch.autocast(device_type=logits.device.type, enabled=False):
            a, b = 2. * (self.weight / 2.).tanh()
            q = hint.float()
            u = q.square() @ self.role
            magnitude = torch.where(u > 0., u.clamp_min(1.e-20).sqrt(), 0.)
            delta = (magnitude * a).index_select(-1, self.group) + q * b.index_select(0, self.group)
            x = logits.float().softmax(-1) * F.pad(delta, (0, 1)).exp()
            return x / x.sum(-1, keepdim=True).clamp_min(1.e-20)

    def select(self, logits, cue, ids):
        values = logits.reshape(-1, 18).index_select(0, ids)
        return self(values, cue.index_select(0, compact(ids)))
