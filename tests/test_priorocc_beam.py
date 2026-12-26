"""Projection, mass and gradients for the view-local categorical beam split."""
import pytest
import torch

from tools.eval import eval_real_nuscenes_v7 as b
beam = b.beam_transport


@pytest.mark.parametrize('mode',beam.MODES)
def test_class_mass_and_signals_are_conserved(mode):
    g = torch.Generator().manual_seed(74)
    p = torch.randn((2,4,2,3),generator=g).softmax(1).requires_grad_()
    semantic = torch.randn((2,17,2,3),generator=g,requires_grad=True)
    live = torch.tensor([0,1,3,6,14,22,25,29,37])
    pixel = (live//24)*6+live%6
    left = torch.tensor([7,8,8,3,0,1,5,7,8])
    right = torch.tensor([7,8,3,2,0,2,5,7,4])
    both = (left!=right).nonzero().flatten()
    q = torch.randn((len(live),17),generator=g).softmax(-1).requires_grad_()
    prob = beam.side_probability(mode,p,semantic,live[both],pixel[both])
    dest,src,share,labels = beam.disaggregate(q,left,right,both,prob)
    assert len(src)==len(live)+len(both) and (share>0).all()
    mass = torch.zeros_like(q).index_add(0,src,share[:,None]*labels)
    torch.testing.assert_close(mass,q)
    torch.testing.assert_close(labels.sum(1),torch.ones_like(share))
    assert torch.equal(dest[:len(q)],left) and torch.equal(dest[len(q):],right[both])
    loss = ((share[:,None]*labels)*dest[:,None]*torch.arange(17)).sum()
    loss.backward()
    assert q.grad.abs().sum()>0
    assert (p.grad is None)==(mode=='equal')
    assert (semantic.grad is None)==(mode in ('equal','depth'))


def test_replicated_edges_do_not_cross_camera_boundaries():
    x = torch.arange(6.).view(2,1,1,3)
    x[1] += 50.
    assert beam.slopes(x).flatten().tolist()==[1.,2.,1.,1.,2.,1.]
    assert not beam.slopes(x[...,:1]).any()


def test_literal_half_centers_and_batch_borders():
    grid = dict(x=(0,4,1),y=(0,2,1))
    xyz = torch.zeros(2,1,1,2,3)
    xyz[...,0] = torch.tensor([.03,2.03])
    ids = torch.arange(4)
    center = torch.tensor([0,2,8,10])
    left,right,split = beam.destinations(xyz,ids,center,ids,grid)
    assert left.tolist()==[0,1,8,9] and right.tolist()==[0,2,8,10]
    assert split.tolist()==[1,3]
    # A tiny beam remains a single copy.
    xyz[...,0] = torch.tensor([.1,.2])
    a,c,t = beam.destinations(xyz,ids,center,ids,grid)
    assert len(t)==0 and a.tolist()==c.tolist()==[0,0,8,8]


def test_direction_is_positive_for_the_correct_neighbour():
    p = torch.tensor([[[[.1,.5,.9]],[[.9,.5,.1]]]])
    sv = torch.tensor([[[[-2.,0.,2.]],[[2.,0.,-2.]]]])
    live,pixel = torch.tensor([1,4]),torch.tensor([1,1])
    both = beam.side_probability('joint',p,sv,live,pixel)
    d = beam.side_probability('depth',p,sv,live,pixel)
    assert both[0,0]>d[0,0]>.5 and both[1,1]<d[1,0]<.5
    torch.testing.assert_close(both.flip(1),beam.side_probability('reverse',p,sv,live,pixel))


@pytest.mark.parametrize('mode',beam.MODES)
def test_two_windows_remain_disjoint_and_backpropagate(monkeypatch,mode):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(674)
    net = b.RealV7BenchModel('Real_v135_'+mode,torch.randn(152,256,1,1)*.02,torch.zeros(152)).eval()
    assert sum(p.numel() for p in net.parameters())==150111 and not net.requires_prior
    x = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*2.
    xyz[...,0] = torch.linspace(-2.,2.,4)
    with torch.no_grad():
        all_rows = net.forward_frame(x,None,xyz,batch_size=2)[0]
        for i in range(2):
            row = net(x[2*i:2*i+2],xyz[2*i:2*i+2])
            torch.testing.assert_close(row,all_rows[i:i+1],atol=1.e-4,rtol=1.e-4)
    pred,_,_,_ = net.train().forward_frame(x,None,xyz,batch_size=2,return_aux=True)
    pred.square().mean().backward()
    for layer in (net.depth_conv,net.lifter.s_vis,net.lifter.v_head):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum()>0
