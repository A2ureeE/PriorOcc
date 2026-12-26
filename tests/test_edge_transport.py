import pytest
import torch

from tools.eval import edge_transport as et


def test_exact_facing_quadrants_no_camera_wrap():
    # right side of the first cell touches left side of its right neighbour
    depth = torch.tensor([[0,9,10,15],[1,7,11,16],[3,4,12,17],[2,1,13,18]])
    label = torch.tensor([[0,1,2,2],[0,1,2,2],[0,1,2,2],[0,1,2,2]])
    q = torch.zeros(2,19,2,4)
    q[:,0]=1
    q[0,:,0,2]=0
    q[0,1,0,2]=1
    a,b,i,j,left,right,e,shift = et.pairs(depth,label,q)
    assert a.tolist()==[0,0] and b.tolist()==[1,1]
    assert i.tolist()==[3,2] and j.tolist()==[9,7]
    assert e.tolist()==[1.,0.] and shift.tolist()==[0.,0.]
    out = et.pairs(depth,label,torch.roll(q,1,1))
    torch.testing.assert_close(e,out[-2])
    assert not et.pairs(depth,label.fill_(-1),q)[0].numel()


def test_two_by_two_margin_and_conservation():
    x = torch.randn(2,8,2,3,requires_grad=True)
    ids = torch.tensor([0,1,0,1])
    targets = (ids,ids+3,ids+1,ids+5,ids,ids+1,torch.tensor([0.,.2,.8,1.]),torch.ones(4))
    for mode in et.MODES:
        loss = et.loss(x.softmax(1),targets,mode)
        grad, = torch.autograd.grad(loss,x)
        assert grad[:,1,0,0].sum()<0 and grad[:,5,0,0].sum()>0
        assert grad[:,1,1,0].sum()>0 and grad[:,5,1,0].sum()<0
        # A global preference for a specific depth cannot solve the assignment.
        torch.testing.assert_close(grad.sum((2,3)),torch.zeros_like(grad.sum((2,3))),atol=1.e-6,rtol=0)
        torch.testing.assert_close(et.loss(x.softmax(1),tuple(t[:0] for t in targets),mode),x.sum()*0)
    with pytest.raises(ValueError):
        et.loss(x.softmax(1),targets,'bad')


def test_vertical_depth_and_geometry_match():
    d = torch.tensor([[3,10],[1,9],[4,11],[2,6]])
    c = torch.tensor([[7,11]]*4)
    q = torch.zeros(1,19,4,2)
    q[:,0]=1
    q[:,0,2:]=0
    q[:,7,2:]=1
    a,b,i,j,left,right,e,_=et.pairs(d,c,q)
    assert i.tolist()==[1,2] and j.tolist()==[10,11]
    assert left.tolist()==[7,7] and right.tolist()==[11,11]
    assert e.tolist()==[1,1]
    assert et.pairs(d,c.fill_(7),q)[0].numel()==0


def test_auxiliary_update_reaches_only_the_depth_logits():
    base = torch.randn(1,8,1,2,requires_grad=True)
    shift = torch.randn_like(base,requires_grad=True)
    dp = (base+shift).softmax(1)
    t = tuple(torch.tensor([x]) for x in (0,1,1,5,7,11,.9,.1))
    out = et.loss(dp,t,'aligned',base)
    torch.testing.assert_close(out,et.loss(dp,t,'aligned'))
    out.backward()
    assert shift.grad is None and base.grad[0,1,0,0]<0 and base.grad[0,5,0,0]>0


def test_edge_training_registration_and_controls():
    from tools.eval import eval_real_nuscenes_v7 as b, run_v95
    assert tuple(run_v95.GROUPS['v110'])==b.EDGE_STUDENTS
    init = torch.zeros(152,256,1,1),torch.zeros(152)
    plain = b.RealV7BenchModel('Real_v96_both',*init)
    for variant in b.EDGE_STUDENTS:
        model = b.RealV7BenchModel(variant,*init)
        model.load_state_dict(plain.state_dict(),strict=True)
        assert model.net.split_route=='both' and not model.requires_prior
        assert variant in b.JOINT_VARIANTS and variant in b.PAIR_VARIANTS
    assert b.EDGE_STUDENTS[0] not in b.CITY_TRAIN
    assert set(b.EDGE_STUDENTS[1:])<=set(b.CITY_TRAIN)
    jobs = dict(run_v95.stages('v110'))
    assert 'v110_uniform' in str(jobs['geometry'][1])
