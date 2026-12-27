"""Hand-constructed examples for external 3D evidence queries and rank scores."""
import pytest
import torch

from tools.eval import transfer_v208 as transfer, measure_v208 as score


def signals():
    q = torch.full((5, 17), .01)
    q[0, 0] = q[1, 1] = q[2, 2] = q[3, 1] = q[4, 2] = .84
    mass = torch.tensor([.2, .3, .1, .4, .05])
    ray = torch.tensor([0, 0, 3, 3, 7])
    ext = torch.zeros_like(q, dtype=torch.double)
    ext[0, 1] = .6
    ext[1, 0] = .4
    ext[2, 2] = .3
    ext[3, 3] = .8
    return q, mass, ray, ext


@torch.inference_mode()
def test_equal_gates_and_marginals_separate_the_value_of_depth_pairing():
    q, m, ray, t = signals()
    arms, info = transfer.alternatives(q, m, ray, t, t, t, t, count=8)
    assert info['max_log_odds_error'] < 1.e-5
    assert info['max_marginal_error'] < 2.e-6
    assert arms['clean'] is q
    assert arms['both'][0, 1].item() == pytest.approx(.7*.01+.3)
    assert arms['both'][1, 0].item() == pytest.approx(.8*.01+.2)
    # .2 * .6 == .3 * .4, so the first ray splits teacher evidence equally.
    assert arms['ray'][0, 1].item() == pytest.approx(.7*.01+.15)
    assert arms['ray'][1, 0].item() == pytest.approx(.8*.01+.10)
    for k in ('ray', 'marginal'):
        torch.testing.assert_close(m[:2]@arms[k][:2], m[:2]@arms['both'][:2])
    torch.testing.assert_close(m[:2]@arms['pairing'][:2], m[:2]@q[:2])
    for v in arms.values():
        torch.testing.assert_close(v[4], q[4])
    for mode in ('physical', 'self', 'lidar'):
        torch.testing.assert_close(arms[mode], arms['both'], rtol=0, atol=0)
    before = {k: v.clone() for k, v in arms.items()}
    t[3] = t[1]
    updated, _ = transfer.alternatives(q, m, ray, t, t, t, t, count=8)
    for k, v in updated.items():
        torch.testing.assert_close(v[:2], before[k][:2], atol=0, rtol=0)


def test_query_axis_order_transform_and_no_clipping_at_outside_voxel():
    logits = torch.zeros(200, 200, 16, 18)
    logits[0, 1, 2, 7] = 2.
    logits[1, 1, 2, 8] = 5.
    pts = torch.tensor([[-39.8, -39.4, .0], [39.8, -39.4, .0]])
    mass, mask = transfer.query(logits, pts)
    assert mask.all() and mass[0].argmax() == 7
    assert mass[0, 7] == pytest.approx(1./(1.+17.*torch.exp(torch.tensor(-2.)).item()))
    t = torch.eye(4, dtype=torch.float64)
    t[0, 3] = .4
    moved, valid = transfer.query(logits, pts, t)
    assert valid.tolist() == [True, False] and moved[0].argmax() == 8 and moved[1].sum() == 0.
    with pytest.raises(ValueError):
        transfer.query(logits, pts+1.)


def test_depth_score_preserves_support_breaks_ties_and_skips_missing_hits():
    q, m, ray, t = signals()
    d = torch.tensor([3, 7, 8, 9, 10])
    live, table = transfer.depth_scores(m, ray, d, t, t, t, t, count=8)
    for p in table.values():
        assert p[~live].count_nonzero() == 0
        torch.testing.assert_close(p.sum(1), live.any(1).double())
        assert p[7, 10] == 1.
    assert table['product'][0, 3].item() == pytest.approx(.5)
    rows = []
    score.rankings(rows, live, table, torch.tensor([0, 0, 1]), torch.tensor([3, 8, 2]),
                   dict(all=torch.ones(3, dtype=torch.bool)))
    result = {row['mode']: row for row in rows}
    assert result['student']['n'] == 3 and result['student']['retained'] == 1
    assert result['student']['hit'] == 0 and result['student']['top3'] == 1
    assert result['uniform']['hit'] == .5 and result['uniform']['brier'] == .5
    assert result['teacher']['hit'] == 1
    with pytest.raises(ValueError):
        transfer.depth_scores(m, ray, torch.tensor([3, 3, 8, 9, 10]), t, t, t, t, count=8)


def test_pairing_and_gate_separation_do_not_use_training_gradients():
    q, m, ray, t = signals()
    with pytest.raises(ValueError):
        transfer.alternatives(q, m, ray, t, t, t, t, count=8)
    t[0, 0] = 1.
    with torch.inference_mode(), pytest.raises(ValueError):
        transfer.alternatives(q, m, ray, t, t, t, t, count=8)
