import pytest
import torch
from tools.eval import competition_v326 as solver


def test_child_budget_and_nonnegative_unassigned_support():
    torch.manual_seed(326)
    prior = torch.randn(30,8,18).softmax(-1)
    q = (torch.rand(30,17).softmax(-1)*.8).sqrt()
    q[0].zero_()
    for name in ('occupied','group','classwise','reverse','fade','balance'):
        evidence = solver.evidence(q,prior,name,True).float()
        assert evidence.shape==(30,8,17) and not evidence[0].any()
        assert evidence.square().sum(2).max()<=1.001
        if name=='fade':
            assert (evidence<=q[:,None]+.0005).all()
    with pytest.raises(ValueError):
        solver.evidence(q,prior[:,:4],'occupied')


def test_uniform_children_and_spatial_reversal():
    torch.manual_seed(78)
    p = torch.randn(3,1,18).softmax(-1).expand(3,8,18)
    q = torch.rand(3,17).softmax(-1)*.8
    for mode in ('occupied','group','classwise','reverse','fade','balance'):
        torch.testing.assert_close(solver.allocate(q,p,mode),q[:,None].expand(-1,8,-1))
    p = torch.rand(3,8,18).softmax(-1)
    direct = solver.allocate(q,p,'classwise')
    torch.testing.assert_close(direct,solver.allocate(q,p,'reverse').flip(1))
    balanced = solver.allocate(q,p,'balance')
    target = solver.scale(p[:,:,:17].sum(2))*q.sum(1,keepdim=True)
    torch.testing.assert_close(balanced.sum(2),target,rtol=1.e-5,atol=2.e-6)


def test_ground_and_person_can_share_one_parent():
    p = torch.zeros(1,8,18)
    p[:,::2,11] = 1.
    p[:,1::2,7] = 1.
    q = torch.zeros(1,17)
    q[:,7],q[:,11] = .3,.4
    geom = solver.allocate(q,p,'occupied')
    semantic = solver.allocate(q,p,'classwise')
    assert geom[:,::2,7].min()>0 and not semantic[:,::2,7].any()
    assert not semantic[:,1::2,11].any()
    torch.testing.assert_close(semantic.mean(1),q)


def test_tiny_spatial_probabilities_cannot_erase_a_parent_vote():
    p = torch.zeros((2,8,18))
    p[0,:,3] = 1.e-23
    p[1,:,3] = 1.e-38
    p[:,:,17] = 1.
    q = torch.zeros(2,17)
    q[:,3] = .1
    for mode in ('classwise','group','occupied','reverse','balance'):
        x = solver.allocate(q,p,mode)
        torch.testing.assert_close(x.mean(1),q)
        assert x.isfinite().all()
