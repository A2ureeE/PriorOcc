"""Training-only credit assignment and equivalence to both original heads."""
import torch
import pytest

from tools.eval import overlap_v316 as loss, forecast_paths as clock, bench_priorocc_window as bench


def random_data():
    torch.manual_seed(316)
    head = clock.PathHead('flux')
    head.occupancy = clock.PathHead('dual')
    with torch.no_grad():
        for p in head.parameters():
            p.normal_()
    votes = torch.rand(4, 5, 101, 4, 18)
    votes[0, :, ::2, 1] = 0.
    votes[1, :, 1::2, 0] = 0.
    labels = torch.randint(0, 18, (4, 5, 101))
    labels[:2][labels[:2] == 2] = 17
    return head, votes, labels


@pytest.mark.parametrize('mode', ['batch', 'pooled', 'union'])
def test_equal_at_first_batch(mode):
    head, votes, labels = random_data()
    v = votes.transpose(0, 1).reshape(5, -1, 4, 18)
    ref = bench.temporal_loss(head, v, labels)
    approx = loss.Overlap(4, mode)(loss.decisions(head, votes), labels, torch.arange(4))
    torch.testing.assert_close(approx, ref)
    for a, b in zip(torch.autograd.grad(approx, list(head.parameters())),
                    torch.autograd.grad(ref, list(head.parameters()))):
        torch.testing.assert_close(a, b, rtol=1.e-4, atol=1.e-6)


def test_replace_and_gradient():
    head, votes, labels = random_data()
    history = loss.Overlap(4, 'pooled')
    all_p = loss.decisions(head, votes).detach().requires_grad_()
    history(all_p[2:], labels[2:], torch.arange(2, 4))
    history(all_p[:2] * .8, labels[:2], torch.arange(2))
    actual = history(all_p[:2], labels[:2], torch.arange(2))
    exact = loss.Overlap(4, 'batch')(all_p, labels, torch.arange(4))
    a, b = [torch.autograd.grad(z, all_p)[0] for z in (actual, exact)]
    torch.testing.assert_close(a[:2], 2*b[:2])
    assert a[2:].count_nonzero() == 0 and not history.records.requires_grad
    assert a[:2, ..., 2].min() > 0.
    assert labels[:2].eq(2).sum() == 0


def test_no_seen_foreground():
    _, votes, labels = random_data()
    p = votes[..., :2, :].transpose(2, 3).requires_grad_()
    value = loss.Overlap(16, 'union')(p, torch.full_like(labels, 17), torch.arange(4))
    value.backward()
    assert torch.isfinite(value) and p.grad.isfinite().all()
