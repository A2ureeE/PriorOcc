import numpy as np
import pytest
import torch

from tools.eval import components_v155 as split
from tools.eval import forecast_paths as fp


def fake_head(seed):
    torch.manual_seed(seed)
    m = fp.PathHead('flux')
    m.occupancy = fp.PathHead('dual')
    for p in m.parameters():
        p.data.normal_(std=.3)
    return m.eval()


@torch.inference_mode()
def test_design_and_shared_queries():
    heads = {'open': fake_head(33), 'winner': fake_head(44)}
    trials = split.factorial(heads)
    assert len(trials) == 8
    for name, trial in trials.items():
        lookup = {'o': heads['open'], 'w': heads['winner']}
        assert torch.equal(trial.occupancy.routes, lookup[name[0]].occupancy.routes)
        assert torch.equal(trial.occupancy.bias, lookup[name[1]].occupancy.bias)
        for param in ('routes', 'bias', 'agreement', 'direction'):
            assert torch.equal(getattr(trial, param), getattr(lookup[name[2]], param))
    pair = torch.rand(2, 5, 3, 7, 18).softmax(-1).half().unbind()
    table = torch.randint(-1, 15, (15, 3))
    selected = torch.randperm(105)
    outputs = split.evaluate(fp, trials, pair, table, selected.numpy())
    votes = fp.query(pair, table, selected)
    for name, head in trials.items():
        assert np.array_equal(outputs[name], head.decide(votes, 4).numpy())


def test_complete_six_order_decomposition():
    # First two switches interact. Split their shared +4 equally between them.
    values = {name: 10+1*(a == 'w')+2*(b == 'w')+3*(c == 'w')+4*(a == b == 'w')
              for name in split.DESIGN for a, b, c in [name]}
    totals = split.effects(values)
    assert totals['routes'] == pytest.approx(3)
    assert totals['bias'] == pytest.approx(4)
    assert totals['semantic'] == pytest.approx(3)
    assert totals['delta'] == pytest.approx(10)
    values.pop('woo')
    with pytest.raises(ValueError):
        split.effects(values)


def test_distinct_tensors():
    heads = {'open': fake_head(1), 'winner': fake_head(2)}
    trials = split.factorial(heads)
    trials['wwo'].occupancy.bias.data.zero_()
    assert not torch.equal(trials['wwo'].occupancy.bias, heads['winner'].occupancy.bias)
    assert not torch.equal(trials['wwo'].occupancy.bias, trials['www'].occupancy.bias)
