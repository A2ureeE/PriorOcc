from copy import deepcopy

import pytest
import torch
from torch import nn

from tools.eval import bench_v195 as b


@pytest.mark.parametrize('triple', [False, True])
def test_original_schedule_and_balanced_positions(triple):
    ids = list(range(2, 414, 2))[:206]
    order = b.plan(ids, 0, 4, 12, triple)
    assert [batch for batch, _ in order] == b.train.batches(ids, 0, 0)[:16]
    arms = b.policy.ARMS if triple else b.policy.ARMS[:2]
    assert all(set(tags) == set(arms) for _, tags in order)
    for tag in arms:
        for j in range(len(arms)):
            assert sum(tags[j] == tag for _, tags in order[4:]) == 12//len(arms)
    with pytest.raises(ValueError):
        b.plan(ids, 0, 4, 48, triple)


def initialize():
    torch.manual_seed(825)
    core = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    core.active_mask = None
    core.visits = {}
    core.mirrored = core.use_history = True
    opt = torch.optim.AdamW(core.parameters(), lr=.01, weight_decay=.0001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=312)
    return core, opt, sch


def step(core, opt, sch, batch, first):
    opt.zero_grad(set_to_none=True)
    before = b.host(core.state_dict())
    x = torch.randn(4, 3)
    y = core(x)
    # Deliberately perturb non-reference branches. The next step must still
    # inherit the reference weights, moments, BN statistics and visits.
    factor = 1 if core.arm == b.FULL else -5
    loss = factor*y.square().mean()
    loss.backward()
    opt.step()
    sch.step()
    core.visits.update(dict.fromkeys(batch['token'], 1))
    return dict(rng=bytes(torch.get_rng_state().numpy()), sample=x, before=before, after=b.host(core.state_dict()))


def assert_equal(a, c):
    assert a.keys() == c.keys()
    for k in a:
        assert torch.equal(a[k], c[k])


@pytest.mark.parametrize('triple', [False, True])
def test_only_reference_advances_after_every_permutation(triple):
    order = b.plan(list(range(206)), 1, 3, 12, triple)
    expected = initialize()
    b.select(expected[0], b.FULL)
    for i, (ids, _) in enumerate(order):
        step(*expected, {'token': ids}, i == 0)
    saved = b.snapshot(*expected, cuda=False)
    actual = initialize()
    for i, (ids, tags) in enumerate(order):
        trials = b.paired(*actual, {'token': ids}, tags, i == 0, cuda=False, step=step)
        target = trials[b.FULL]
        for tag, value in trials.items():
            assert torch.equal(value['sample'], target['sample'])
            assert_equal(value['before'], target['before'])
            if tag != b.FULL:
                assert not torch.equal(value['after']['2.weight'], target['after']['2.weight'])
    replayed = b.snapshot(*actual, cuda=False)
    assert torch.equal(replayed['cpu'], saved['cpu'])
    assert replayed['visits'] == saved['visits'] and replayed['schedule'] == saved['schedule']
    assert_equal(replayed['model'], saved['model'])
    for i, state in replayed['optimizer']['state'].items():
        assert_equal(state, saved['optimizer']['state'][i])


def test_delta_and_throughput_exclude_warmup():
    def record(warm, t):
        return dict(order=b.policy.ARMS[:2], warmup=warm,
            arms={tag: dict(seconds=t*(2-i), peak_allocated_MiB=10+i, peak_reserved_MiB=20,
                            losses=dict(loss=1+i/4), norm=4.)
                  for i, tag in enumerate(b.policy.ARMS[:2])})
    records = [record(True, 1000.), record(False, 1.), record(False, 3.)]
    result = b.summarize(records)
    assert result[b.FULL]['windows_s'] == 1.
    assert result['replay_early']['windows_s'] == 2.
    assert result['replay_early']['speedup'] == 2.
    assert result['replay_early']['max_loss_delta'] == {'loss': .25}
    assert result['replay_early']['faster_pairs'] == 2
    broken = deepcopy(records)
    broken[1]['arms'].pop(b.FULL)
    with pytest.raises(ValueError):
        b.summarize(broken)
