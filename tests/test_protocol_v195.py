from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tools.eval import protocol_v195 as p, check_v195 as audit, student_run_v175 as base


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
        self.layer1 = nn.Conv2d(4, 4, 3, padding=1)
        self.layer2 = nn.Conv2d(4, 4, 3, padding=1, stride=2, groups=2)
        self.layer3 = nn.Conv2d(4, 6, 3, padding=1, stride=2)
        self.layer4 = nn.Conv2d(6, 8, 3, padding=1, stride=2)
        self.lat0 = nn.Conv2d(6, 4, 1)
        self.lat1 = nn.Conv2d(8, 4, 1)
        self.fpn0 = nn.Conv2d(4, 4, 3, padding=1)

    def encode(self, x, return_scales):
        assert not return_scales
        x = self.layer2(self.layer1(self.stem(x)))
        x = self.layer3(x)
        low, high = self.lat0(x), self.lat1(self.layer4(x))
        return self.fpn0(low+F.interpolate(high, size=low.shape[-2:], mode='nearest'))


@pytest.mark.parametrize('bf16', [False, True])
def test_all_replays_preserve_features_and_every_derivative(bf16):
    torch.manual_seed(49)
    x = torch.randn(12, 3, 16, 32)
    net = TinyBackbone().eval()
    hashes, counts, storage = [], [], []
    for arm in p.ARMS:
        net.zero_grad(set_to_none=True)
        meter = audit.Meter(net)
        meter.phase = 'current'
        with meter.saved.scope(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            y = p.encode(net, x, arm)
        meter.phase = 'backward'
        y.float().square().mean().backward()
        meter.close()
        grads = [(k, v.grad) for k, v in net.named_parameters()]
        assert all(t is not None for _, t in grads)
        hashes.append(audit.named_hash([('features', y), *grads]))
        counts.append(meter.mac['backward'])
        storage.append(sum(meter.saved.bytes.values()))
        assert meter.calls['current'] == 8
        assert not net.stem[1].num_batches_tracked
    assert len(set(hashes)) == 1
    assert counts[0] > counts[1] > counts[2] == 0
    assert storage[0] < storage[1] < storage[2]


@pytest.mark.parametrize('arm', p.ARMS)
def test_no_recomputation_in_no_grad_and_reject_updating_stats(arm):
    net = TinyBackbone().eval()
    x = torch.randn(12, 3, 16, 32)
    meter = audit.Meter(net)
    with torch.no_grad(), meter.saved.scope():
        y = p.encode(net, x, arm)
    assert not y.requires_grad and sum(meter.calls.values()) == 8 and not meter.saved.bytes
    meter.close()
    with pytest.raises(ValueError):
        p.encode(net.train(), x, arm)
    with pytest.raises(ValueError):
        p.encode(net.eval(), x, 'unknown')


def test_saved_storage_deduplicates_aliases_and_ignores_model_weights():
    net = nn.Conv2d(3, 2, 1)
    x = torch.randn(2, 3)
    saved = audit.Saved(net)
    for t in (x, net.weight, x[0], net.bias, x.T):
        saved.pack(t)
    assert sum(saved.bytes.values()) == 24 and sum(saved.saved.values()) == 1


def test_gmac_handles_groups_strides_and_padding():
    layer = nn.Conv2d(6, 8, (3, 5), (2, 1), (1, 3), (1, 2), groups=2)
    x = torch.randn(3, 6, 18, 22)
    assert audit.conv_mac(layer, x) == layer(x).numel()*3*3*5



def synthetic():
    return [dict(identity=dict(mode=arm, seed=0), tokens=['a'], indices=[0], audit_sha256='audit',
                 runtime='test', gradients=1, norm=1., branch_norms=[1.], losses={'loss': 1.},
                 hashes={'all_gradients': 'matching'}, mac=dict(current=10, history=10, backward=cost),
                 saved_storage_bytes={'torch.float32': 100-cost})
            for arm, cost in zip(p.ARMS, (10, 4, 0))]


def test_compare_rejects_missing_replay_and_changes():
    rows = synthetic()
    totals = audit.compare(rows)['totals']
    assert totals['replay_full']['fractional_encoder_saving'] == 0
    assert totals['replay_early']['fractional_encoder_saving'] == .12
    assert totals['replay_none']['fractional_encoder_saving'] == .2
    with pytest.raises(ValueError):
        audit.compare(rows[:2])
    for field, replacement in [('hashes', {}), ('losses', {}), ('tokens', ['b']), ('runtime', 'other')]:
        altered = deepcopy(rows)
        altered[1][field] = replacement
        with pytest.raises(ValueError):
            audit.compare(altered)
    rows[1]['identity']['seed'] = 1
    with pytest.raises(ValueError):
        audit.compare(rows)


def test_private_runner_keeps_original_trainer_and_order():
    local = p.runner()
    for tag in p.ARMS:
        assert local.recipe(tag) is p
        with pytest.raises(ValueError):
            base.recipe(tag)
    with pytest.raises(ValueError):
        local.recipe('reflect')
    assert local.batches(206, 1, 5, 4) == base.batches(206, 1, 5, 4)
