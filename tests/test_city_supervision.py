import pytest
import torch

from tools.eval import city_supervision as cs
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import run_v95
from tools.eval.audit_teacher_taxonomy import partition
from tools.eval.audit_teacher_directions import analyze


def test_binary_only_groups_receive_equal_gradients():
    x = torch.randn(1,17,1,1,requires_grad=True)
    q = torch.zeros(1,19,1,1)
    q[:,11] = 1
    v = cs.binary_loss(x,q)
    torch.testing.assert_close(v,-x.softmax(1)[:,cs.DYNAMIC].sum().log())
    v.backward()
    for indices in (cs.DYNAMIC,[i for i in range(17) if i not in cs.DYNAMIC]):
        grad = x.grad[:,indices]
        assert torch.allclose(grad,grad.mean().expand_as(grad))
    assert x.grad[0,7] < 0 and x.grad[0,11] > 0
    # Neither sky nor train is a parked-vehicle or road label.
    q.zero_()
    q[:,10] = q[:,16] = .5
    assert cs.binary_loss(x,q)==0


def test_missing_categories_and_ambiguous_cells():
    q = torch.zeros(1,19,1,1)
    q[:,0] = 1.
    x = torch.zeros(1,17,1,1,requires_grad=True)
    cs.semantic_loss(x,q).backward()
    missing = sorted(set(range(17))-set(cs.SHARED))
    assert missing == [0,5,8,9,12] and not x.grad[:,missing].any()
    x.grad = None
    cs.semantic_loss(x,q,full=True).backward()
    assert (x.grad[:,missing]>0).all()
    s = torch.zeros_like(x)
    s[:,8] = 1
    teacher = torch.zeros_like(x)
    teacher[:,4] = 1
    parts = partition(s,teacher)
    assert parts['disjoint_unsupported']==1 and parts['disjoint_shared']==0
    assert dict(analyze(x.softmax(1),s,teacher))['all'].tolist()==[1,1,1,0]


def test_edge_identity_does_not_require_matching_class_numbers():
    q = torch.rand(2,19,3,4).softmax(1)
    x = torch.randn(2,17,3,4)
    a = cs.edge_loss(x,q)
    torch.testing.assert_close(a,cs.edge_loss(x.roll(3,1),q.roll(-2,1)))
    assert cs.edge_loss(x,x.softmax(1))==0


@pytest.mark.parametrize('mode',cs.MODES[1:])
def test_frozen_targets_and_equal_inference(mode, monkeypatch):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    x = torch.randn(6,17,3,4,requires_grad=True)
    q = torch.rand(6,19,6,8,requires_grad=True)
    hard = (q.detach()*64).byte()
    loss = cs.loss(x,(hard,q),mode)
    loss.backward()
    assert q.grad is None and torch.isfinite(x.grad).all() and x.grad.norm()>0
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    feat = torch.randn(6,256,3,4)
    pts = torch.rand(6,88,3,4,3)*3.
    torch.manual_seed(972)
    base = b.RealV7BenchModel('Real_v96_both',*init).eval()
    torch.manual_seed(972)
    model = b.RealV7BenchModel('Real_v106_'+mode,*init).eval()
    assert not model.requires_prior and model.net.split_route=='both'
    with torch.no_grad():
        torch.testing.assert_close(model(feat,pts),base(feat,pts),rtol=0,atol=0)


def test_control_and_forecast_are_teacher_free():
    assert tuple(run_v95.GROUPS['v106'])==b.CITY_STUDENTS
    jobs = dict(run_v95.stages('v106'))
    assert 'v106_plain' in str(jobs['geometry'][1])
    for k,cmd in jobs.items():
        assert 'v106_teacher.pt' not in str(cmd)
        if k.endswith('_fit'):
            assert 'v86_rgb.pt' in str(cmd)
