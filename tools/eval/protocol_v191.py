"""Same-step temporal reuse for the v150 RGB student, with isolated ablations."""
from collections import defaultdict
import heapq

import numpy as np
import torch
from torch import nn

from tools.eval import protocol_v150 as views, windows_v173 as windows

train = views.train
adapter = train.ar.adapter
ARMS = ('frozen',) + tuple(f'{kind}_{change}' for kind in ('pairs', 'chain')
                          for change in ('native', 'sync', 'reuse'))
SOURCES = (views, windows, adapter)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ancestry(ds):
    """Map only training anchors to their measured past, including non-anchor history."""
    require(ds.split == 'train' and len(ds) and
            len(ds) == len(ds.indices) == len(ds.tokens) == len(ds.scenes) == len(set(ds.tokens)),
            'Expected unique training anchors')
    previous = {}
    last = -1
    for token, scene, i in zip(ds.tokens, ds.scenes, ds.indices):
        require(last < i < len(ds.infos) and i >= 2, 'Expected ordered complete windows')
        row, old = ds.infos[i], ds.infos[i-1]
        require(row['token'] == token and old['token'] == row['prev'] and
                old['scene_name'] == row['scene_name'] == scene and
                old['token'] not in (token, ''), 'Misaligned raw history')
        previous[token] = row['prev']
        last = i
    return previous


def _packs(ds, blocks, rng):
    # Match the two largest remaining pools. Re-randomize ties rather than
    # always assigning the same two scenes to each other.
    bins = defaultdict(list)
    for block in blocks:
        bins[ds.scenes[block[0]]].append(block)
    for pool in bins.values():
        rng.shuffle(pool)
    queue = [(-len(pool), rng.random(), scene) for scene, pool in bins.items()]
    heapq.heapify(queue)
    while queue:
        both = [heapq.heappop(queue) for _ in range(min(2, len(queue)))]
        if len(both) == 1:
            remaining = bins[both[0][-1]]
            for j in range(0, len(remaining), 2):
                yield sum(remaining[j:j+2], [])
            return
        yield sum([bins[key].pop() for _, _, key in both], [])
        for _, _, key in both:
            if bins[key]:
                heapq.heappush(queue, (-len(bins[key]), rng.random(), key))


def batches(ds, arm, seed, epoch, size=4):
    """Rotate block boundaries every two visits. Shuffle batches every epoch."""
    require(arm in ARMS and size == 4 and seed >= 0 and epoch >= 0, 'Unexpected B4 schedule')
    previous = ancestry(ds)
    if arm == 'frozen':
        return train.batches(list(range(len(ds))), seed, epoch, size)
    width = 2 if arm.startswith('pairs_') else 4
    rng = np.random.default_rng(np.random.SeedSequence([191, width, seed, epoch//2]))
    runs = []
    for i, t in enumerate(ds.tokens):
        if not i or previous[t] != ds.tokens[i-1]:
            runs.append([])
        runs[-1].append(i)
    blocks, end = [], []
    for run in runs:
        # Do not wrap at scene boundaries or gaps in valid anchors.
        offset = int(rng.integers(0, min(len(run), width)))
        if offset:
            end.append(run[:offset])
        for k in range(offset, len(run), width):
            group = run[k:k+width]
            (blocks if len(group) == width else end).append(group)
    ready = []
    for block in _packs(ds, blocks, rng) if width == 2 else blocks:
        (ready if len(block) == size else end).append(block)
    rng.shuffle(end)
    remainder = [i for group in end for i in group]
    n = len(remainder) // size * size
    ready.extend(remainder[j:j+size] for j in range(0, n, size))
    np.random.default_rng(np.random.SeedSequence([191, 0, seed, epoch])).shuffle(ready)
    if n < len(remainder):
        ready.append(remainder[n:])
    require(sorted(i for group in ready for i in group) == list(range(len(ds))) and
            len(ready) == (len(ds)+size-1)//size, 'Omitted or repeated anchors')
    return ready


def links(previous, tokens):
    """Index of a current prediction usable as history, or -1 for an extra read."""
    index = {t: i for i, t in enumerate(tokens)}
    require(len(index) == len(tokens) and len(tokens) and all(t in previous for t in tokens),
            'Unknown or repeated anchor')
    return tuple(index.get(previous[t], -1) for t in tokens)


def flags(tokens, parents, seed, visit, sync):
    """A linked chain borrows the earliest observation's orientation, per camera."""
    tags = []
    for start in range(len(tokens)):
        j = start
        hops = 0
        while sync and parents[j] != -1:
            j = parents[j]
            hops += 1
            require(0 <= j < len(tokens) and hops < len(tokens), 'Cyclic or unknown observation chain')
        tags.extend(views.orientation(tokens[j], c, seed, visit) for c in range(6))
    return tuple(tags)


class GroupedWindows(torch.utils.data.Dataset):
    """Read each observation and GT file once per batch. No persistent cache."""

    split = 'train'

    def __init__(self, ds):
        require(ds.split == 'train', 'No validation targets in grouped loader')
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]

    def __getitems__(self, ids):
        ds = self.ds
        frames = [ds._index(i) for i in ids]
        require(len(frames) and len(set(frames)) == len(frames), 'Repeated or empty input')
        observations, labels, rows = {}, {}, []
        for i, t in zip(ids, frames):
            meta = ds.geometry(i)
            require(meta['image_valid'].all() and ds.infos[t-1]['token'] == ds.infos[t]['prev']
                    and ds.infos[t]['scene_name'] == ds.infos[t+4]['scene_name'],
                    'Batch crosses a timeline boundary')
            missing = [f not in observations for f in (t-1, t)]
            if any(missing):
                rgb = windows.window['load_rgb'](dict(meta, image_valid=missing))
                for j, f in enumerate((t-1, t)):
                    if missing[j]:
                        observations[f] = torch.from_numpy(rgb[j])
            for f in range(t, t+5):
                if f not in labels:
                    labels[f] = tuple(torch.from_numpy(x) for x in ds._target(f))
            row = {key: torch.from_numpy(meta[key]) for key in ('K', 's2e', 'image_valid', 'prev2cur', 'gaps')}
            row.update(token=ds.tokens[i], rgb=torch.stack([observations[t-1], observations[t]]),
                       gt=torch.stack([labels[f][0] for f in range(t, t+5)]),
                       mask=torch.stack([labels[f][1] for f in range(t, t+5)]), lidar_path=ds._lidar[t])
            rows.append(row)
        return rows


def same_observation(batch, parents):
    """Check bytes and the actual frustum, not just timestamps, before reuse."""
    for i, j in enumerate(parents):
        if j >= 0:
            for field in ('rgb', 'K', 's2e'):
                require(torch.equal(batch[field][i, 0], batch[field][j, 1]),
                        'Different observations for one history token: '+field)


def subset(x, ids):
    chunks = [x[6*i:6*i+6] for i in ids]
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)


@torch.no_grad()
def history(now, separate, parents):
    """Copy only detached logits. Retain the original device-specific precision."""
    dtype = torch.float16 if now.is_cuda else now.dtype
    if all(i < 0 for i in parents):
        return separate.detach().to(dtype)
    output = torch.empty_like(now, dtype=dtype)
    k = 0
    for i, j in enumerate(parents):
        if j < 0:
            output[i].copy_(separate[k])
            k += 1
        else:
            output[i].copy_(now[j].detach())
    require(k == len(separate), 'Misaligned compact history')
    return output



class Student(views.Student):
    """Keep both RGB timestamps and all targets. Reuse only same-step spatial logits."""

    def _freeze_statistics(self):
        # This must run after each spatial.train(), including the reset after
        # history. Keep affine parameters trainable. Never read a later frame's
        # batch statistics in the earlier anchor's forward.
        for layer in self.spatial.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                require(layer.track_running_stats, 'No fixed spatial statistics')
                layer.eval()

    def train(self, mode=True):
        super().train(mode)
        self._freeze_statistics()
        return self

    def configure(self, arm, seed):
        require(arm in ARMS and self.spatial.variant == train.BASE_MODEL and self.use_history,
                'Expected the causal v96 RGB student')
        super().configure('reflect', seed)
        self.arm = arm
        self.previous = ancestry(self.projector) if self.projector is not None else {}
        self._freeze_statistics()

    def _past(self, frame, ids):
        original = self.active_mask
        self.spatial.eval()
        try:
            with torch.no_grad():
                self.active_mask = subset(original, ids)
                compact = adapter.SpatialFrame(subset(frame.rgb, ids), subset(frame.points, ids), None)
                out = self._frame(compact, False)[0]
                return out.half() if out.is_cuda else out
        finally:
            self.active_mask = original
            self.spatial.train(self.training)
            self._freeze_statistics()

    def forward(self, return_loss=True, rescale=False, **batch):
        if not return_loss:
            require(not self.training and self.projector is None and not self.previous,
                    'Inference must be separate from the training split')
            return super().forward(return_loss=False, rescale=rescale, **batch)
        require(self.training and self.active_mask is not None and self.use_history
                and not self.encoder.training and self.projector is not None,
                'Run train_step with a configured history model')
        tokens = tuple(batch['token'])
        visits = {self.visits[t]-1 for t in tokens}
        require(len(visits) == 1, 'Mixed augmentation visits')
        parents = links(self.previous, tokens)
        same_observation(batch, parents)
        if self.arm.endswith(('_sync', '_reuse')):
            self.active_mask = torch.tensor(flags(tokens, parents, self.seed, visits.pop(), True),
                                             dtype=torch.bool, device=self.weights.device)
        if not self.arm.endswith('_reuse'):
            parents = (-1,) * len(tokens)
        inputs = adapter.prepare_inputs(batch, self.weights.device, training=True)
        require(inputs.history_rows == tuple(range(len(tokens))), 'Training must have a real past')
        missing = [i for i, j in enumerate(parents) if j == -1]
        require(missing, 'A history chain requires an initial observation')
        separate = self._past(inputs.previous, missing)
        target = adapter.prepare_targets(batch, self.projector, self.weights.device)
        current, dp, aux, _ = self._frame(inputs.current, True)
        old = history(current, separate, parents)
        del separate
        return self._losses(inputs, target, current, dp, aux, old)
