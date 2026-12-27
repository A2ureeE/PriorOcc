import itertools

import numpy as np
import pytest
import torch

from tools.eval import static_v185 as fast


def head():
    module = fast.base.train.fp.PathHead('flux')
    module.occupancy = fast.base.train.fp.PathHead('dual')
    return module


def features(x, t, distance=100.):
    values, labels = x[:, :, :17].topk(2, 2)
    source = labels[:, :, 0]
    total = x*t['gb']
    gap = total[:, :, 17]-total[:, :, :17].amax(2)
    cap = (x[:, :, :17]*t['envelope']).scatter(2, source[:, :, None], 0.).amax(2)
    world = (x[:, :, :17]*t['sb']).argmax(2).masked_fill(gap>0, 17)
    confidence = x.gather(2, world[:, :, None]).squeeze(2)
    return torch.stack([source.float(), values[:, :, 0], values[:, :, 1],
                        x[:, :, 17], gap, cap, world.float(), confidence,
                        torch.full_like(gap, distance)], 2)


@pytest.mark.parametrize('scale', [0., .5, 1.2])
@torch.inference_mode()
def test_bounds_randomized(scale):
    torch.manual_seed(12)
    model = head()
    for p in model.parameters():
        p.normal_(std=scale)
    t = fast.constants(model)
    active = torch.tensor(list(itertools.product((False, True), repeat=4))).repeat_interleave(128, 0)
    x = torch.randn(len(active), 4, 18).mul(3.).softmax(2)*active[:, :, None]
    feat = features(x, t)
    total = 0
    for step in range(5):
        predicted = model.decide(torch.cat([x, x[:, :2]], 1), step)
        free, c, simple, tight = fast.bounds(feat, t, step)
        assert not (free & tight).any()
        assert not (simple & ~tight).any()
        assert not (predicted[free] != 17).any()
        assert torch.equal(predicted[tight], c[tight])
        total += int(tight.sum())
    assert total > 0


def test_ties_and_off_grid():
    t = fast.constants(head())
    x = torch.zeros(16, 4, 18)
    x[1, :, 11] = 1
    x[2, :, 15] = 1
    x[3, :, 17] = 1
    x[4, :, [11, 17]] = .5
    x[5, :, [11, 15]] = .5
    free, label, simple, tight = fast.bounds(features(x, t), t, 3)
    assert free.nonzero().flatten().tolist() == [3]
    assert simple.nonzero().flatten().tolist() == [1, 2]
    assert torch.equal(simple, tight)
    assert label[simple].tolist() == [11, 15]


def test_future_car_is_not_an_empty_column():
    t = fast.constants(head())
    x = torch.zeros(16, 4, 18)
    x[:, :, 17] = 1
    x[0, :, 11], x[0, :, 17] = 1, 0
    x[3, 2:, 4], x[3, 2:, 17] = 1, 0
    world, rules = fast.alternatives(features(x, t, 4), 1)
    assert world[3] == 17 and rules['whole_road'][3] and not rules['quiet_road'][3]
    assert not rules['stable'][3]
    actual = world.clone()
    actual[3] = 4
    info = fast.risks(actual, world, rules, (actual, actual >= 0, actual == 4, actual == 4), {})
    rows = {r['mode']: r for r in info}
    assert rows['whole_road']['hazard_lost'] == 1
    assert rows['quiet_road']['hazard_lost'] == 0
    _, far = fast.alternatives(features(x, t, 8), 4)
    assert far['quiet_road'][3] and not far['horizon_road'][3]


def test_nearby_dynamic_guard_and_no_detection():
    mask = torch.zeros(10, 10, dtype=torch.bool)
    assert fast.distances(mask).min() > 100
    mask[2, 3] = True
    d = fast.distances(mask)
    assert d[2, 3] == 0 and d[6, 5] == 4 and d[7, 9] == 6


def test_hazard_uses_visible_train_labels_and_forecast_map_only():
    class Fixture:
        indices = [0]
        infos = [dict(forecast=dict(future_tokens=['later'])), dict(token='later')]

        @staticmethod
        def _target(i):
            x = np.full((1, 3, 16), 17, np.uint8)
            if i:
                x[:, :, 1] = 4
            else:
                x[0, :2, 0] = 11
                x[0, 1, 1] = 4
            return x, np.ones_like(x, dtype=bool)
    table = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 0, 0]])
    _, _, traffic, hazard = fast.future_labels(Fixture(), 0, table, 1)
    assert int(traffic.sum()) == 3
    assert hazard.nonzero().flatten().tolist() == [33]
