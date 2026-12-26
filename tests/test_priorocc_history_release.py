"""One-sided transfer of old dynamic evidence under an observed vacancy."""
import torch

from tools.eval import forecast_paths as fp


def test_release_requires_a_rise_in_free_and_preserves_total_mass():
    now = torch.zeros(5,18)
    old = torch.zeros_like(now)
    old[:4,4] = .8
    old[:4,17] = .2
    now[0,17] = 1.
    now[1,7] = 1.
    now[2] = old[2]
    # Missing now[3] is not a free observation, old[4] is also missing.
    now[4,17] = 1.
    rates = torch.zeros(18,requires_grad=True)
    updated = fp.release_history(now,old,rates)
    torch.testing.assert_close(updated.sum(1),old.sum(1))
    torch.testing.assert_close(updated[1:],old[1:])
    torch.testing.assert_close(updated[0,[4,17]],torch.tensor([.48,.52]))
    updated[0,17].backward()
    assert rates.grad[4]>0 and rates.grad.count_nonzero()==1


def test_history_free_readout_ignores_all_old_scores_and_roundtrips():
    torch.manual_seed(88)
    x = torch.rand(9,6,18)
    y = x.clone()
    y[:,[1,3,4,5]] = 0.
    for mode in ['current','dual','release']:
        h = fp.PathHead(mode)
        with torch.no_grad():
            for v in h.parameters():
                v.normal_()
        a = h(x,3)
        torch.testing.assert_close(fp.PathHead.restore(mode,h.record())(x,3),a)
        assert torch.equal(a,h(y,3)) == (mode=='current')
        torch.testing.assert_close(a.sum(1),torch.ones(9))
        a[:,0].sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.parameters())


def test_no_past_and_equal_free_leave_dual_and_release_identical():
    x = torch.rand(15,6,18)
    x[:,[1,3]]=0.
    dual, release = fp.PathHead('dual'),fp.PathHead('release')
    torch.testing.assert_close(dual(x,4),release(x,4))
    x[:,[1,3]] = x[:,[0,2]]
    torch.testing.assert_close(dual(x,4),release(x,4))


def test_visibility_is_not_normalized_as_a_class_vote_and_uses_both_origins():
    import pytest
    old = torch.zeros(2,1,1,18)
    old[...,4] = 1.
    now = old.clone()
    vis = torch.tensor([[[[.8,0.]]],[[[.4,.4]]]])
    maps = torch.tensor([[1,1,0],[-1,0,1]])
    x = fp.query((old,now,vis),maps)
    torch.testing.assert_close(x[:,6,:4],torch.tensor([[.4,.4,.8,0.],[0.,0.,.4,.4]]))
    full,pruned,dual = (fp.PathHead(mode) for mode in ('cdf','pruned','dual'))
    torch.testing.assert_close(full(x,1)[0,17],torch.tensor(.15))
    torch.testing.assert_close(pruned(x,1)[0,17],torch.tensor(.05))
    torch.testing.assert_close(full(x,1)[1],pruned(x,1)[1])
    torch.testing.assert_close(dual(x,1),dual(x[:,:6],1))
    with pytest.raises(ValueError,match='visibility'):
        full(x[:,:6],1)
    full(x,1)[:,17].sum().backward()
    assert (full.agreement.grad[1,:,1]>0).all()
