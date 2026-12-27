import pytest
import torch
from tools.eval import ray_queries_v187 as q


def test_camera_recovery_and_batched_pixel_projection():
    z = torch.arange(88)[:,None,None]*.5+1.25
    y = torch.arange(16)[None,:,None]
    x = torch.arange(44)[None,None,:]
    points = torch.stack(torch.broadcast_tensors((x-21.5)*z/32,(y-7.5)*z/32,z),-1)
    shifts = torch.tensor([[1.,.3,1.6],[-.5,.2,1.4]])
    cameras = (points[None]+shifts[:,None,None,None,:]).repeat_interleave(6,0)
    mats = q.camera_matrices(cameras)
    uv = points[[1,35,82],[3,8,13],[0,22,41]]
    xyz = uv[None]+shifts[:,None,:]
    pix,depth,ok = q.project(xyz,mats)
    assert ok.all()
    assert torch.equal(pix[0],torch.tensor([132,374,613]))
    assert torch.equal(pix[1],pix[0]+4224)
    assert torch.equal(depth,torch.tensor([[1,35,82],[1,35,82]]))
    assert not q.project(xyz-100.,mats)[2].any()
    with pytest.raises(ValueError):
        q.camera_matrices(cameras[:1])


def test_allocations_are_nonnegative_and_use_only_their_own_camera_budget():
    torch.manual_seed(187)
    c = torch.randn(20,17,dtype=torch.float64,requires_grad=True)
    p = torch.rand(20,dtype=torch.float64,requires_grad=True)
    d = p*torch.arange(20).ne(7)
    prob = c.softmax(-1)
    agreement = torch.rand_like(prob)+.25
    pi = torch.rand(6,17,dtype=torch.float64).softmax(-1)
    pixel = torch.arange(20)%5
    arms = [q.allocate(prob,d,pi,agreement,pixel,len(pi),mode)
            for mode in ('matched','product','shared')]
    total = q.reduce(arms[0],pixel,len(pi))
    assert (total>=0).all() and (total<=pi).all() and not total[-1].any()
    assert not torch.allclose(arms[0],arms[1]) and not torch.allclose(arms[0],arms[2])
    torch.testing.assert_close(arms[1].sum(1),arms[0].sum(1))
    for values in arms:
        assert not values[7].any() and values.isfinite().all()
        torch.testing.assert_close(q.reduce(values,pixel,len(pi)),total)
        gradients = torch.autograd.grad(values.square().sum(),(p,c),retain_graph=True)
        assert all(g.isfinite().all() and g.norm()>0 for g in gradients)


def test_invalid_query_does_not_change_other_sites():
    anchors = torch.eye(17)[:2]
    pixels = torch.tensor([0,0,1])
    q0 = torch.ones((3,17))/17
    current = q.allocate(q0,torch.tensor([1.,0.,1.]),anchors,q0,pixels,2,'matched')
    assert torch.equal(current[1],torch.zeros_like(current[1]))
    assert current[0,0]==current[2,1] and current.count_nonzero()==2


def test_recovered_depth_conditionals_match_original_live_lift_across_batches():
    from tools.eval import protocol_v150 as ref
    torch.manual_seed(147)
    net = ref.train.b.pv6.JointEnergyLifter()
    net.v_head.weight.data.normal_()
    dp,anchor,alpha,u,v = net.forward_marginal(torch.randn(12,88,16,44),torch.randn(12,64,16,44))
    pix = torch.tensor([0,1,703,704,4223,4224,6569,8447,8447])
    depth = torch.tensor([0,87,1,77,34,49,0,28,52])
    valid = torch.arange(len(pix)).ne(4)
    cam,hw = pix//704,pix%704
    expected = net.compute_live_joint_q(anchor,None,alpha,u,v,cam,depth,pix,hw,88,704)
    qry = q.Query(torch.arange(len(pix)),pix,depth,valid)
    answer,mass,base = q.read(qry,dp,(anchor,alpha,u,v,net))
    torch.testing.assert_close(answer,expected,atol=0,rtol=0)
    torch.testing.assert_close(mass,dp.reshape(12,88,704)[cam,depth,hw]*valid,atol=0,rtol=0)
    torch.testing.assert_close(base[pix],anchor.flatten(2)[cam,:,hw].softmax(1))
    torch.testing.assert_close(q.allocate(answer,mass,base,answer,pix,len(base),'repeat'),
                               expected*mass[:,None])


def test_singleton_cannot_distinguish_class_controls_and_empty_never_transfers():
    torch.manual_seed(112)
    pix = torch.tensor([1,3,2,1,5,3])
    prior = torch.randn(6,17).softmax(-1)
    cond = torch.randn(6,17).softmax(-1)
    conf = torch.rand_like(cond)+.5
    depth = torch.tensor([.1,.15,.3,0.,.09,0.])
    scores = [q.allocate(cond,depth,prior,conf,pix,6,name)
              for name in ('matched','product','shared')]
    for other in scores[1:]:
        torch.testing.assert_close(scores[0],other,rtol=1.e-5,atol=1.e-7)
    for score in scores:
        assert score[3].count_nonzero()+score[5].count_nonzero()==0


def test_proposals_select_min_free_and_keep_distinct_xyz_on_second_sample():
    z = torch.arange(88)[:,None,None]*.5+1.25
    y = torch.arange(16)[None,:,None]
    x = torch.arange(44)[None,None,:]
    points = torch.stack(torch.broadcast_tensors(z,(x-21.5)*z/32,(y-7.5)*z/32),-1)
    cameras = points[None].expand(12,-1,-1,-1,-1)
    base = torch.zeros(2,200,200,16)
    base[0,126,101,2] = -2.
    base[0,126,101,8] = -2.
    base[1,126,101,1] = -2.
    base[1,126,101,5] = -2.
    qry = q.propose(base[...,None].expand(-1,-1,-1,-1,18),cameras)
    zyx = qry.voxel.view(2,200,200,2)
    assert torch.equal(zyx[:,101,126]%16,torch.tensor([[2,8],[1,5]]))
    assert torch.equal(zyx[:,101,126,0]//16,torch.tensor([20326,60326]))
    assert qry.pixel[:80000].max()<4224 and qry.pixel[80000:].min()>=4224
    assert not qry.valid.view(2,200,200,2)[:,101,49].any()
    assert qry.valid.view(2,200,200,2)[:,101,126].all()
