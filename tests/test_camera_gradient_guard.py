"""The low-rank joint prior wakes up in two steps."""
import pytest
import torch
from tools.eval.check_camera_core import check_gradients,window


def test_two_step_factor_gradients_and_disconnection_guard():
    torch.manual_seed(123)
    net = window.bench.pv7.JointEnergyLifterV7(4,17,8,rank=2)
    opt = torch.optim.AdamW(net.parameters(),lr=1.e-5)
    args = torch.randn(2,8,2,3),torch.randn(2,4,2,3)
    names = ['joint_class_factor','joint_depth_factor']
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        depth = net.forward_marginal(*args)[0]
        depth[:,2].sum().backward()
        norms = [float(head.weight.grad.norm()) for head in (net.v_head,net.u_head)]
        check_gradients(names,norms,initial_factor=i==0)
        with pytest.raises(ValueError):
            check_gradients(names,norms,initial_factor=i!=0)
        opt.step()


@pytest.mark.parametrize('v',[0.,-1.,float('nan'),float('inf')])
def test_never_allow_disconnected_or_nonfinite_primary_gradients(v):
    for key in ('prelift_class','joint_class_factor','future_geometry','future_class','height_table'):
        with pytest.raises(ValueError):
            check_gradients([key],[v],initial_factor=True)
    with pytest.raises(ValueError):
        check_gradients(['joint_depth_factor'],[v],initial_factor=False)
