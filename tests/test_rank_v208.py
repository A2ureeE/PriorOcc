"""Synthetic low-rank and score bookkeeping checks independent of M1 weights."""
import numpy as np
import torch

from tools.eval import rank_v208 as rank, summary_v208 as report


@torch.no_grad()
def test_two_axes_and_anchor_gauge():
    torch.manual_seed(208)
    u = torch.randn(3, 7, 2, dtype=torch.double).tanh()
    v = torch.randn(3, 2, 17, dtype=torch.double).tanh()
    shift = torch.randn(3, 1, 17, dtype=torch.double)
    q = (u@v+shift).softmax(-1)
    b = (2.*(u@v)-shift).softmax(-1)
    w = torch.rand(3, 7, 1, dtype=torch.double)+.1
    w /= w.sum(1, keepdim=True)
    scores, residuals = rank.approximations(q, b, w)
    assert (residuals['rank1'] > 1.e-7).all()
    for arm in ('rank2', 'rank4', 'fixed_u', 'fixed_v'):
        assert (residuals[arm] < 1.e-20).all()
        wanted = rank.centered(b, w, (q*w).sum(1, keepdim=True))
        measured = rank.centered(scores[arm], w, (q*w).sum(1, keepdim=True))
        torch.testing.assert_close(measured, wanted, rtol=0., atol=1.e-10)
    # Enumerate all class pairs on one table for a hand-verifiable odds bound.
    row = b[0].log()
    odds = row[:, :, None]-row[:, None, :]
    brute = (odds[:, None]-odds[None]).abs().max()
    torch.testing.assert_close(rank.largest_odds(b)[0], brute)


@torch.no_grad()
def test_active_ray_independence_and_singleton_svd():
    torch.manual_seed(182)
    counts = torch.tensor([1, 2, 0, 7, 6])
    pixel = torch.repeat_interleave(torch.arange(len(counts)), counts)
    u = torch.rand(len(pixel), 2)
    v = torch.rand(5, 2, 17)
    q = (u[:, None, :]@v[pixel]).squeeze(1).softmax(-1)
    b = torch.randn_like(q).softmax(-1)
    w = torch.rand(len(q))+.1
    fits, meta = rank.fits(q, b, w, pixel, 1., count=5)
    assert meta['multiple'] == 3 and meta['active'] == 4 and meta['old_max'] < 8.
    assert meta['rank4'] <= meta['rank2'] <= meta['rank1']
    changed = b.clone()
    changed[pixel == 3] = q[pixel == 3]
    out, _ = rank.fits(q, changed, w, pixel, 1., count=5)
    for arm in rank.FIT:
        assert meta[arm+'_marginal_error'] < 2.e-6
        torch.testing.assert_close(fits[arm][pixel != 3], out[arm][pixel != 3])
        torch.testing.assert_close(fits[arm][0], q[0])
        if arm != 'rank1':
            torch.testing.assert_close(out[arm][pixel == 3], q[pixel == 3], rtol=1.e-5, atol=1.e-6)


def test_score_consistency_and_empty_union():
    m = np.zeros((18, 18), dtype=np.int64)
    m[7, 7] = 2
    m[7, 4] = 3
    m[4, 4] = 1
    m[4, 17] = 2
    m[17, 7] = 1
    m[17, 17] = 5
    scores, matrix = report.metrics(m)
    np.testing.assert_allclose(scores['miou'], 100.*(2./6.+1./6.)/17.)
    np.testing.assert_allclose(scores['dynamic'], 100.*(2./6.+1./6.)/8.)
    np.testing.assert_allclose(scores['geo'], 100.*6./9.)
    np.testing.assert_allclose(scores['ped_precision'], 100.*2./3.)
    np.testing.assert_allclose(scores['ped_recall'], 40.)
    assert np.count_nonzero(matrix) == 3

def test_attribution_recovers_mislabel_and_vacancy_rates():
    cm = np.zeros((18, 18), dtype=np.int32)
    cm[7, 7] = 2
    cm[7, 4] = 3
    cm[7, 17] = 5
    cm[0, 7] = 1
    cm[17, 7] = 6
    matrix = np.broadcast_to(cm, (3, 2, 8, 5, 4, 18, 18))
    rows = report.attribution(np.array(report.SCENES), matrix)
    row, = [r for r in rows if r['time'] == 'future' and r['category'] == 7 and r['region'] == 'all'
            and r['decision'] == 'joint' and r['mode'] == 'clean']
    assert row['truth'] == 3*4*10 and row['recall'] == 20 and row['missed'] == 50
    assert row['wrong_nonempty'] == 30 == row['to_4']
    assert row['false_from_nonempty'] == 10 == row['from_0'] and row['false_from_empty'] == 60
    np.testing.assert_allclose(row['iou'], 200./17)
    np.testing.assert_allclose(row['precision'], 200./9)
