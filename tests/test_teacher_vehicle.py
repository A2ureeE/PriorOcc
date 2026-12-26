import torch

from tools.eval import teacher_members as tm
from tools.eval import city_supervision as city


def test_grouping_removes_only_the_within_vehicle_term():
    rng = torch.Generator().manual_seed(153)
    z = torch.randn(4,17,3,6,generator=rng,requires_grad=True)
    y = torch.rand(4,19,6,12,generator=rng,requires_grad=True)
    inputs = ((None,y),torch.ones_like(z))
    full = tm.loss(z,*inputs,'soft')
    grouped = tm.loss(z,*inputs,'ordinary')
    mass = city.distribution(y)[:,(15,13,14)]
    inside = -(mass*z[:,(3,4,10)].log_softmax(1)).sum(1).mean()
    torch.testing.assert_close(grouped+inside,full)
    reference, = torch.autograd.grad(full-inside,z)
    actual, = torch.autograd.grad(grouped,z)
    torch.testing.assert_close(actual,reference,atol=1e-8,rtol=1e-5)
    for mode in ('stop','tied'):
        score = tm.loss(z,*inputs,mode)
        torch.testing.assert_close(grouped,score)
        g,t = torch.autograd.grad(score,(z,y),allow_unused=True)
        assert t is None
        vehicle = (3,4,10)
        keep = [c for c in range(17) if c not in vehicle]
        torch.testing.assert_close(g[:,keep],actual[:,keep])
        if mode=='stop':
            assert not g[:,vehicle].any()
        else:
            avg = actual[:,vehicle].mean(1,keepdim=True)
            torch.testing.assert_close(g[:,vehicle],avg.expand_as(g[:,vehicle]))


def test_row_control_preserves_cell_total_and_camera_row_marginals():
    mass = torch.rand(6,6,4,8)
    mass[2,:,1] = 0
    mass[3,:,:,3] = 0
    row = tm.row_control(mass)
    assert torch.isfinite(row).all()
    for axis in (1,3):
        torch.testing.assert_close(row.sum(axis),mass.sum(axis))
    torch.testing.assert_close(row,tm.row_control(mass.flip(3)).flip(3))
    z = torch.randn(6,17,4,8)
    expected = tm.vehicle_group(z,row,'stop')
    torch.testing.assert_close(expected,tm.vehicle_group(z,mass,'row'))


def test_vehicle_permutation_does_not_teach_car_instead_of_bus():
    mass = torch.rand(3,6,4,8)
    z = torch.randn(3,17,4,8)
    for name in tm.GROUPED:
        torch.testing.assert_close(tm.vehicle_group(z,mass,name),
                         tm.vehicle_group(z,mass[:,[0,2,5,3,4,1]],name))
