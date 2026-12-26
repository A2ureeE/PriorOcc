"""CPU-only checks for frozen source transfer and its matched controls."""
import numpy as np
import pytest
import torch

from tools.eval import motion_candidate_v102 as mc


def heads():
    return {m: mc.fp.PathHead(m).eval() for m in ('current', 'dual', 'flux')}


def test_projection_xy_and_missing_cameras():
    q = torch.zeros(6, 17, 16, 44)
    s2e = np.tile(np.eye(4), (6, 1, 1))
    s2e[2:, 2, 3] = 2  # Behind cameras 2..5.
    K = np.tile(np.array([[100., 0., 352.], [0., 100., 128.], [0., 0., 1.]]), (6, 1, 1))
    # XY = (0.2, -0.2), z = 1 m. Image cell (23, 6).
    q[0, 4, 6, 23] = .8
    q[1, 7, 6, 23] = .4
    values, valid = mc.project_prior(q, s2e, K)
    torch.testing.assert_close(values[100*200+99], torch.tensor([.4, .2]))
    assert valid[100*200+99] and not valid[0]
    assert values[99*200+100].sum() == 0
    assert not values[~valid].any()


def test_direction_common_support_and_cold_start():
    q = torch.tensor([[.8, .6], [.3, .1], [.5, .5], [.5, .5]])
    old = torch.tensor([[1., .1], [.2, .8], [.2, .8], [.2, .8]])
    valid = torch.ones(4, dtype=torch.bool)
    seen = torch.tensor([True, True, False, True])
    score = mc.contrast((q, valid), (old, seen), torch.tensor([1, 2, 0, -1]))
    torch.testing.assert_close(score[0], torch.tensor([.6, -.5]))
    assert not score[1:].any()
    assert not mc.contrast((q, valid), None, None).any()
    assert not mc.contrast((q, valid), (old, seen), torch.arange(4)).any()


def test_mass_conserved_per_source():
    r = torch.linspace(-1, 1, 81)
    w = torch.tensor([.62, .2, .08, .1])
    shift = mc.transfer(r, w)
    a, c = w[0] - shift, w[2] + shift
    assert (a >= 0).all() and (c >= 0).all()
    torch.testing.assert_close(a+c, torch.full_like(r, .7))
    assert a[-1] == 0 and c[0] == 0
    torch.testing.assert_close((shift+mc.transfer(-r, w))/2, .5*(w[0]-w[2])*r.abs())


@pytest.mark.parametrize('k', [0, 1, 4])
def test_same_weight_controls_identity_and_nonmobile_protection(k):
    torch.manual_seed(2026)
    h = heads()
    with torch.no_grad():
        for model in h.values():
            for param in model.parameters():
                param.normal_()
    fixed = mc.fp.PathHead.restore('fixed_flux', dict(
        occupancy=h['dual'].record(), semantic=h['flux'].record()))
    obs = [torch.rand(5, 4, 3, 18).half() for _ in range(2)]
    ids = torch.arange(60)
    table = torch.randint(-1, 20, (20, 3))
    x = mc.fp.query(obs, table, ids)
    p = mc.predict(h, obs, table, ids, k, torch.zeros(20, 2))
    assert torch.equal(p[0], h['current'].decide(x, k))
    assert torch.equal(p[1], h['dual'].decide(x, k))
    assert torch.equal(p[2], fixed.decide(x, k))
    assert torch.equal(p[2].expand_as(p[3:]), p[3:])
    r = torch.rand(20, 2)*2-1
    altered = mc.predict(h, obs, table, ids, k, r)
    assert torch.equal(altered[-1], mc.predict(h, obs, table, ids, k, -r)[-1])
    sem = h['flux'](x, k)[:, :17].argmax(1)
    keep = ((sem != 4) & (sem != 7)) | (k == 0)
    assert torch.equal(altered[:, keep], p[:, keep])
    subset = ids[::3]
    assert torch.equal(mc.predict(h, obs, table, subset, k, r), altered[:, subset])


def test_transfer_removes_ghost_and_adds_arrival_at_other_site():
    h = heads()
    with torch.no_grad():
        for name in ('dual', 'flux'):
            h[name].routes[1].copy_(torch.tensor([8., .001, 2., .001]).log())
    now = torch.zeros(2, 1, 1, 18)
    now[0, 0, 0, 4] = 1
    now[1, 0, 0, [4, 5, 17]] = torch.tensor([.15, .30, .55])
    # Static world warp swaps sources. Only the car at source 0 moves.
    obs = (torch.zeros_like(now), now)
    table = torch.tensor([[1, 1, 0], [0, 0, 1]])
    r = torch.tensor([[1., 0.], [0., 0.]])
    p = mc.predict(h, obs, table, torch.arange(2), 1, r)
    assert p[2].tolist() == [17, 4]
    assert p[3].tolist() == [4, 17]
    assert p[4].tolist() == [17, 4]
