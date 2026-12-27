import itertools

import pytest
import torch

from tools.eval import tight_v185 as fast
from tools.eval import future_v185 as future


def head():
    model = fast.base.train.fp.PathHead('flux')
    model.occupancy = fast.base.train.fp.PathHead('dual')
    return model.double()


def test_pair_inequality_including_imbalanced_weights():
    values = torch.linspace(0., 1., 41, dtype=torch.float64)
    p, q = values[:, None], values[None, :]
    for weight in (.001, .01, .3, .5, .88, .999):
        w = torch.tensor(weight, dtype=torch.float64)
        v = 1.-w
        rho = .5/(w*v).sqrt()
        assert ((p-q).abs()*(w*p+v*q) <= rho*(w*p.square()+v*q.square())+1.e-13).all()
        for g, s in ((.5, -.8), (-.1, .7), (-.8, .2), (.7, .2)):
            lam = rho*max(0., g+abs(s))
            actual = (w*p+v*q)*(g*(p-q).abs()+s*(p-q)).exp()
            bound = w*p*(lam*p).exp()+v*q*(lam*q).exp()
            secant = w*p*(1.+p*(lam.exp()-1.))+v*q*(1.+q*(lam.exp()-1.))
            torch.testing.assert_close(actual.maximum(bound), bound)
            torch.testing.assert_close(bound.maximum(secant), secant)


def test_lower_polynomial_valid_for_both_signs():
    x = torch.linspace(-30., 30., 12001, dtype=torch.float64)
    assert (fast.lower_exp(x) <= x.exp()+1.e-12).all()
    assert fast.lower_exp(torch.tensor([0.])).item() == 1.


@pytest.mark.parametrize('sigma', (0., .2, .7, 1.3))
@torch.inference_mode()
def test_packed_class_bounds_match_full_path(sigma):
    torch.manual_seed(72)
    model = head()
    for p in model.parameters():
        p.normal_(std=sigma)
    t = fast.constants(model)
    active = torch.tensor(list(itertools.product((False, True), repeat=4))).repeat_interleave(160, 0)
    votes = (torch.randn(len(active), 4, 18, dtype=torch.float64)*3.).softmax(2)*active[:, :, None]
    features = fast.describe(votes, t)
    seen = 0
    for k in range(5):
        winner = model.decide(torch.cat((votes, votes[:, :2]), 1), k)
        for mode in fast.MODES:
            free, c, known = fast.certify(features, t, active, k, mode)
            assert torch.equal(c[known], winner[known])
            assert (winner[free] == 17).all() and not (free & known).any()
            seen += int(known.sum())
    assert seen


def test_exact_does_not_accept_tie_or_unknown():
    t = fast.constants(head())
    x = torch.zeros(5, 4, 18, dtype=torch.float64)
    x[0, :, 11] = 1.
    x[1, :, 15] = 1.
    x[2, :, 17] = 1.
    x[3, :, [15, 17]] = .5
    active = x.sum(2)>0
    for mode in fast.MODES:
        skip, c, known = fast.certify(fast.describe(x, t), t, active, 1, mode)
        assert skip.nonzero().flatten().tolist() == [2]
        assert known.nonzero().flatten().tolist() == [0, 1]
        assert c[known].tolist() == [11, 15]


def test_tile_geometry():
    columns = torch.ones(128, 16, dtype=torch.bool)
    columns[:, 2] = False
    assert fast.tile_count(columns.flatten(), 16) == 0
    assert fast.tile_count(columns.flatten(), 1) == 30
    for h in (1, 2, 4, 8, 16):
        assert fast.tile_count(torch.ones(2048, dtype=torch.bool), h) == 32


def test_contiguous_space_layouts_and_guard():
    x = torch.ones(200, 200, 16, dtype=torch.bool)
    x[0, 0, 0] = False
    for shape in future.LAYOUTS:
        assert future.count_blocks(x.flatten(), shape) == x.numel()//(shape[0]*shape[1]*shape[2])-1
    with pytest.raises(ValueError, match='current frame'):
        future.probe(None, None, None, None, 0, None)


@torch.inference_mode()
def test_directional_future_only_jensen_for_imbalanced_weights():
    torch.manual_seed(3)
    model = head()
    for p in model.parameters():
        p.normal_(std=.8)
    directions = future.constants(model, True)
    future_only = future.constants(model, False)
    assert (directions['lam'] <= future_only['lam']).all()
    assert (future_only['lam'] <= fast.constants(model)['lam']).all()
    votes = (torch.randn(2500, 4, 18, dtype=torch.float64)*3.).softmax(2)
    votes[::3, 0] = 0
    votes[::9, 1] = 0
    active = votes.sum(2) > 0
    for k in range(1, 5):
        expected = model.decide(torch.cat((votes, votes[:, :2]), 1), k)
        for t in (future_only, directions):
            free, c, known = fast.certify(fast.describe(votes, t), t, active, k, 'jensen')
            assert (expected[free] == 17).all()
            assert torch.equal(expected[known], c[known])
