import pytest
import torch
from tools.eval import priority_v258 as p


def test_priority_isolated_and_total_per_category_is_conserved():
    g = torch.Generator().manual_seed(1722)
    target = torch.rand(4,4224,17,generator=g)
    target[target<.9] = 0.
    target[:,:,4] = 0.
    ext = torch.rand(4,4224,17,generator=g).softmax(-1)
    target /= target.sum(-1,keepdim=True).clamp_min(1.e-8)
    ref,_ = p.priority(target,ext,[0,2,3],'balanced')
    for mode in p.MODES:
        weights,stats = p.priority(target,ext,[0,2,3],mode)
        assert stats['error']<1.e-7
        assert not weights[1].count_nonzero() and not weights[target==0].count_nonzero()
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(weights.sum((0,1)),ref.sum((0,1)))
        t,z = target.clone(),ext.clone()
        t[1],z[1] = float('nan'),float('nan')
        unchanged,_ = p.priority(t,z,[0,2,3],mode)
        assert torch.equal(weights,unchanged)
    with pytest.raises(ValueError):
        p.priority(target,ext,[1,2,2],'balanced')


def test_compatible_priority_and_hard_mining_point_in_opposite_directions():
    target = torch.zeros(1,2,17)
    target[:,:,0] = 1.
    teacher = target.clone()
    teacher[:,1] = 0.
    yes,_ = p.priority(target,teacher,[0],'clear')
    no,_ = p.priority(target,teacher,[0],'hard')
    torch.testing.assert_close(yes,no.flip(1))
    assert yes[0,0,0]>yes[0,1,0]
