"""No CUDA, no data. Verify both coordinates against an independent 2 by 2 solution."""
import itertools

import pytest
import torch

from tools.eval import oracle_v181 as o


def solve(q, row_mass, desired):
    """Bisection of a single free cell at given row, column and odds."""
    ratio = float(q[0, 0]*q[1, 1]/(q[0, 1]*q[1, 0]))
    a, b = row_mass.tolist()
    c = float(row_mass @ desired[:, 0])
    lo, hi = max(0., c-b), min(a, c)
    for _ in range(80):
        x = (lo+hi)/2
        if x*(b-c+x) < ratio*(a-x)*(c-x):
            lo = x
        else:
            hi = x
    return q.new_tensor([[x/a, (a-x)/a], [(c-x)/b, (b-c+x)/b]])


def example():
    # Two cells with the same local position but in distinct cameras of
    # different batch rows. A third cell has no accepted endpoint.
    q = torch.tensor([[.8, .2], [.1, .9], [.45, .55], [.3, .7], [.52, .48]])
    p = torch.tensor([2, 2, 4226, 4226, 3])
    d = torch.tensor([4, 15, 4, 15, 9])
    m = torch.tensor([.03, .07, .8, .1, .2])
    n = 4227
    hd = torch.zeros((4, n), dtype=torch.long)
    hc = torch.full_like(hd, -1)
    hd[:, 2] = torch.tensor([4, 15, 15, 10])
    hc[:, 2] = torch.tensor([1, 1, 0, 1])
    hd[0, 4226] = 4
    hc[0, 4226] = 0
    hd[0, 3] = 7
    hc[0, 3] = 1
    return q, m, p, n, d, (hd, hc)


@torch.inference_mode()
def test_oracle_preserves_coordinates():
    q, m, p, n, d, hits = example()
    copies = [t.clone() for t in (q, m, p, d, *hits)]
    arms, stats = o.variants(q, m, p, n, d, hits)
    assert tuple(arms) == o.MODES and arms['clean'] is q
    assert (stats['labels'], stats['retained'], stats['sites'], stats['cells']) == (6, 4, 3, 2)
    torch.testing.assert_close(arms['both'], torch.tensor([
        [.4, .6], [.3, .7], [.725, .275], [.3, .7], [.52, .48]]))
    for source, target in itertools.product(('clean', 'both'), repeat=2):
        key = {('clean', 'clean'): 'clean', ('clean', 'both'): 'marginal',
               ('both', 'clean'): 'pairing', ('both', 'both'): 'both'}[source, target]
        for start in (0, 2):
            reg = slice(start, start+2)
            ref = solve(arms[source][reg].double(), m[reg].double(), arms[target][reg].double())
            torch.testing.assert_close(arms[key][reg].double(), ref, atol=2.e-7, rtol=0.)
        assert torch.equal(arms[key][4], q[4])
    for x, y in zip((q, m, p, d, *hits), copies):
        assert torch.equal(x, y)
    pairs = torch.tensor([[2, 4, 15, 1, 0], [2, 10, 15, 1, 0]])
    score = o.visible_pairs(arms, p, d, n, pairs)
    assert score['pairs'] == 2 and score['pair_retained'] == 1
    assert score['clean_wins'] == score['marginal_wins'] == 0
    assert score['both_wins'] == score['pairing_wins'] == 0


@torch.inference_mode()
def test_empty_support_and_permutation():
    q, m, p, n, d, hits = example()
    arms, _ = o.variants(q, m, p, n, d, hits)
    order = torch.tensor([3, 0, 4, 2, 1])
    permuted, _ = o.variants(q[order], m[order], p[order], n, d[order], hits)
    empty, stats = o.variants(q, m, p, n, d, (hits[0], torch.full_like(hits[1], -1)))
    for key in o.MODES:
        torch.testing.assert_close(permuted[key], arms[key][order])
        assert torch.equal(empty[key], q)
    assert stats['retained'] == stats['labels'] == 0


@torch.inference_mode()
def test_seventeen_way_odds_and_invariance():
    g = torch.Generator().manual_seed(181)
    q = (4*torch.randn(44, 17, generator=g)).softmax(1)
    m = torch.rand(44, generator=g).clamp_min(.02)
    p, d = torch.arange(44)//11, torch.arange(44)%11
    hits = (torch.arange(4)[:, None].expand(4, 4),
            torch.randint(17, (4, 4), generator=g))
    arms, _ = o.variants(q, m, p, 4, d, hits)
    for original, transformed in (('clean', 'marginal'), ('both', 'pairing')):
        ldiff = (arms[original].double().log()-arms[transformed].double().log()).reshape(4, 11, 17)
        residual = ldiff - ldiff[:, :1] - ldiff[:, :, :1] + ldiff[:, :1, :1]
        assert residual.abs().max() < 1.e-6
    for original, transformed in (('clean', 'pairing'), ('both', 'marginal')):
        moved = (arms[original].double()-arms[transformed].double())*m[:, None]
        assert moved.reshape(4, 11, 17).sum(1).abs().max() < 1.e-6


def test_no_training_or_duplicate_site():
    q, m, p, n, d, hits = example()
    with pytest.raises(ValueError, match='autograd'):
        o.variants(q, m, p, n, d, hits)
    with torch.inference_mode(), pytest.raises(ValueError, match='Duplicate'):
        d[1] = d[0]
        o.variants(q, m, p, n, d, hits)
