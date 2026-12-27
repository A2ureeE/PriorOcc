"""Train an auxiliary image classifier, export the unchanged reflect network."""
from contextlib import nullcontext
from math import isfinite
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from tools.eval import city_supervision as city, protocol_v150 as views, region_v205 as region
from tools.eval import bench_priorocc_window as window

ARMS = dict.fromkeys(region.MODES, 6)
PROTOCOL = 'training_only_regional_city_distribution'
b = views.train.b
SOURCES = (region, city, views, *views.SOURCES, window, window.images.source, b.pv7, b.pv6, b.surface)
CACHE = '97386ad25d9b5ef1e6ca8e8ae0581e1e53661545e3086e6418ace6f1dbe91004'


def attach(data, pack):
    if data.split != 'train' or data.foreground is not None or hasattr(data, 'maps'):
        raise ValueError('Expected unmodified RGB training windows')
    ids, _ = b.scene_split(pack['scenes'], 5)
    if len(set(data.ids)) != 206 or not set(data.ids).issubset(ids):
        raise ValueError('Expected original mini training anchors only')
    cache, sha = city.load(Path('work_dirs/v106_teacher.pt'), ids, pack['gt_paths'])
    if sha != CACHE:
        raise ValueError('Unexpected SegFormer source')
    maps = {Path(pack['gt_paths'][i]).parent.name: region.tiles(cache[i][1]) for i in data.ids}
    if len(maps) != 206 or set(data.depth) != set(maps):
        raise ValueError('Unpaired training tokens')
    data.teacher_sha256, data.maps = sha, maps


class Student(views.Student):
    def configure(self, arm, seed):
        if (arm not in ARMS or not self.use_history or self.spatial.variant != views.train.BASE_MODEL
                or self.projector is None or self.projector.split != 'train'
                or self.projector.teacher_sha256 != CACHE or hasattr(self.head, 'region205')):
            raise ValueError('Configure once on matched training inputs')
        super().configure('reflect', seed)
        self.arm = arm
        # The readout group is already managed by the shared optimizer.
        # Initialize on CPU, preserving both CPU and GPU sampling streams.
        with torch.random.fork_rng(devices=[]):
            self.head.region205 = region.RegionHead().to(self.weights.device)

    def state_dict(self, *args, **kwargs):
        """The shared writer expects a deployable state and saves optimizer separately."""
        state = super().state_dict(*args, **kwargs)
        prefix = args[1] if len(args) > 1 else kwargs.get('prefix', '')
        name = prefix+'head.region205'
        for mapping in (state, getattr(state, '_metadata', {})):
            for key in list(mapping):
                if key == name or key.startswith(name+'.'):
                    del mapping[key]
        return state

    def _encode(self, rgb):
        scales = self.encoder.encode(rgb, return_scales=True)
        return scales[0], self.head.region205(*scales)

    def _frame(self, frame, train):
        if not train:
            return super()._frame(frame, False)
        mask = self.active_mask
        if not self.training or mask is None:
            raise ValueError('Expected a complete reflected train_step')
        rgb = views.reflect(frame.rgb, mask)
        with (torch.autocast('cuda', dtype=torch.bfloat16) if rgb.is_cuda else nullcontext()):
            if self.checkpointing and rgb.is_cuda:
                feat, regional = checkpoint(self._encode, rgb, use_reentrant=False)
            else:
                feat, regional = self._encode(rgb)
        # The per-camera flags are transient and intentionally outside checkpoint replay.
        y, dp, aux, other = self.spatial.forward_frame(views.reflect(feat, mask), None, frame.points,
                                                      batch_size=len(rgb)//6, return_aux=True)
        aux['region205'] = views.reflect(regional, mask)
        return y, dp, aux, other

    def _losses(self, inputs, t, y, dp, aux, previous):
        scores = aux.pop('region205')
        losses = super()._losses(inputs, t, y, dp, aux, previous)
        target = None
        if self.arm != 'blank':
            target = torch.cat([self.projector.maps[token] for token in inputs.tokens]).to(scores.device)
        group, fine = region.objectives(scores, target, self.arm)
        return dict(losses, loss_region_group=group, loss_region_member=fine)

    def train_step(self, data, optimizer=None, **kwargs):
        result = super().train_step(data, optimizer, **kwargs)
        result['log_vars']['region205_'+self.arm] = 1.
        return result


def restore(model, meta):
    """No teacher files, auxiliary parameters, or augmentation on inference."""
    rows = meta.get('training') or ()
    details = meta.get('details') or {}
    arm = meta.get('mode')
    if (arm not in ARMS or len(rows) != ARMS[arm] or meta.get('epochs') != len(rows)
            or details.get('experiment') != 'v205' or details.get('protocol') != PROTOCOL
            or details.get('teacher_sha256') != CACHE or meta.get('teacher') != CACHE
            or meta.get('model') != views.train.BASE_MODEL or not meta.get('use_history')
            or meta.get('temporal_objective') != 'independent' or model.projector is not None
            or hasattr(model.head, 'region205')):
        raise ValueError('Mismatch in the training-only regional experiment')
    for i, row in enumerate(rows, 1):
        if (row.get('epoch') != i or row.get('region205_'+arm) != 1.
                or sum(k.startswith('region205_') for k in row) != 1):
            raise ValueError('Unmatched training arm')
        for key, enabled in (('group', arm != 'blank'), ('member', arm in ('region', 'shift'))):
            x = row.get('loss_region_'+key)
            if x is None or not isfinite(x) or x < 0 or (x > 0) != enabled:
                raise ValueError('Unexpected regional supervision')
    views.Student.configure(model, 'reflect', meta['seed'])
    model.arm = arm
