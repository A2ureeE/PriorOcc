import numpy as np
import torch

from tools.eval import donor_v224 as d, rays_v224 as r
from tools.eval.temporal_grid_v203 import Box


def test_rigid_rotation_and_ego():
    xyz = d.centres(np.arange(d.SIZE))
    before = np.eye(4)
    before[:3, 3] = [.2, .2, .8]
    after = before.copy()
    after[0, 3] += 4
    after[:2, :2] = [[0, -1], [1, 0]]
    h = np.array([1., .3, .3])
    a = d.geometry(np.eye(4), {2: Box(4, before, h)})
    b = d.geometry(np.eye(4), {2: Box(4, after, h)})
    labels = np.full(d.SIZE, 17, np.uint8)
    old, new = np.ravel_multi_index([[101, 110], [100, 101], [4, 4]], d.SHAPE)
    labels[old] = 4
    scores = d.lookup(b, a, labels, xyz, True)
    assert scores['rigid'][new] == 4 and scores['ego'][new] == scores['reverse'][new] == 17
    assert scores['rigid'][old] == 17 and scores['clear'][old] == d.UNKNOWN
    assert scores['ego'][old] == 4 and d.consensus(scores['ego'], scores['rigid'])[old] == d.UNKNOWN


def test_camera_local_and_matched():
    x = torch.arange(r.N)[:, None].expand(r.N, r.D).contiguous()
    assert torch.equal(r.adjacent(x)[:, 0], x[:, 0] ^ 1)
    a, b = torch.tensor([[2., -2.], [0., 0.]]), torch.tensor([[1., -1.], [1., -1.]])
    (pa, pb), err = r.same_budget([a, b])
    assert err == 0 and torch.equal(pa, pb) and not pa[1].any()


def test_skip_invisible_first_and_reverse_order():
    label = np.array([4, 11, 4], np.uint8)
    mask = np.array([True, True, False])
    slots = np.ones((3, r.D), int)
    slots[0, 0], slots[1, 0], slots[2, 4] = 0, 2, 0
    row, fg, bg, groups = r.labels(label, mask, slots, mask, mask, mask)
    assert row.tolist() == [0, 2] and fg.tolist() == [0, 4] and bg.tolist() == [1, 0]
    assert groups['low_known'].tolist() == [True, False]
    assert groups['background_first'].tolist() == [False, True]
