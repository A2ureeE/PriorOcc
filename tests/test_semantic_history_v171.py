from types import SimpleNamespace
import pytest
import torch

from tools.eval import semantic_history_v171 as h


def sample(seed=101):
    g = torch.Generator().manual_seed(seed)
    q = (3*torch.randn(219,17,generator=g,dtype=torch.double)).softmax(1)
    p = torch.rand(len(q),generator=g,dtype=q.dtype)
    pixel = torch.randint(0,14,p.shape,generator=g)
    depth = torch.randint(0,88,p.shape,generator=g)
    old = (3*torch.randn(219,18,generator=g,dtype=q.dtype)).softmax(1)[:,:17]
    valid = torch.rand(len(q),generator=g)>.2
    return q,p,pixel,17,depth,old,valid


def test_each_pixel_both_margins_and_polarity():
    args = sample()
    q,p,pixel,count = args[:4]
    views = {k:h.reassign(*args,k) for k in h.MODES}
    for v in views.values():
        assert v.min()>=-1e-15
        torch.testing.assert_close(v.sum(1),q.sum(1),rtol=1e-12,atol=1e-12)
    for name,reference in [('isolated',q),('trade',views['pooled']),('opposite',views['pooled'])]:
        assert (views[name]-reference).abs().amax()>.01
        torch.testing.assert_close(h.aggregate(p[:,None]*views[name],pixel,count),
                                   h.aggregate(p[:,None]*reference,pixel,count),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(views['trade']+views['opposite'],2*views['pooled'])


def test_direction_collision_and_weak_neighbours():
    q = torch.zeros(4,17)
    q[:,4],q[:,7] = .55,.45
    p = torch.tensor([.75,.25,.75,.25])
    pix = torch.tensor([0,0,1,1])
    old = torch.zeros_like(q)
    old[0::2,7],old[1::2,4] = 1.,1.
    ok = torch.ones(4,dtype=torch.bool)
    args = q,p,pix,2,torch.tensor([1,24,1,2]),old,ok
    result = h.reassign(*args,'isolated')
    assert result[0,7]>result[2,7]>q[0,7] and result[1,4]>q[1,4]
    assert result.min()>=0
    assert h.reassign(q,p,pix,2,args[4],old,torch.tensor([False,True,True,False]),'isolated').equal(q)


@pytest.mark.parametrize('mode',h.MODES)
def test_gradient_history_detached_and_neutral(mode):
    q,p,pix,count,z,hist,valid = sample()
    q.requires_grad_()
    p.requires_grad_()
    hist.requires_grad_()
    out = h.reassign(q,p,pix,count,z,hist,valid,mode)
    out.square().mean().backward()
    assert hist.grad is None and q.grad.norm()>0 and torch.isfinite(q.grad).all()
    if mode in ('isolated','trade','opposite','pooled'):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    assert torch.equal(h.reassign(q,p,pix,count,z,hist,valid&False,mode),q)
    empty = h.reassign(q[:0],p[:0],pix[:0],count,z[:0],hist[:0],valid[:0],mode)
    assert empty.shape==(0,17)


def test_frame_order_and_inactive_rows():
    volume = torch.zeros(2,200,200,16,18,dtype=torch.float16)
    volume[0,1,3,0,4] = 1.
    volume[1,0,3,0,7] = 1.
    pose = torch.eye(4).repeat(3,1,1)
    pose[2,0,3] = .4
    xyz = torch.tensor([[-39.4,-38.6,-.8]]*3+[[60.,0.,2.]])
    pix = torch.tensor([0,h.PIXELS,3*h.PIXELS-1,0])
    lookup = h.History('trade',volume,(0,2),pose,logits=False)
    vals,valid = lookup.gather(pix,xyz)
    assert valid.tolist()==[True,False,True,False]
    assert vals[0,4]==1 and vals[2,7]==1 and vals.sum()==2
    with pytest.raises(ValueError):
        h.History('direct',volume,(2,0),pose)
    with pytest.raises(ValueError):
        lookup.at_sites(None,None,None,1,None,None)


def test_live_callback_sees_selected_sites_only():
    from tools.eval import eval_real_nuscenes_v7 as b
    vbasis = b.pv6.LearnableVerticalBasis()
    pts = torch.zeros(6,4,1,1,3)
    pts[...,2] = torch.arange(4).view(1,4,1,1)
    pts[1,0,:,:,0] = -41.
    prob = torch.tensor([.5,.1,.3,.1]).view(1,4,1,1).expand(6,-1,-1,-1)
    seen = []
    def capture(q,p,pixel,count,bins,xyz):
        assert count==6 and len(q)==11 and p.min()>.25
        torch.testing.assert_close(bins.float(),xyz[:,2])
        assert pixel.bincount().tolist()==[2,1,2,2,2,2]
        seen.append(True)
        return q
    b.pv7.lift_compact_v7(pts,prob,torch.zeros(6,64,1,1),torch.ones(6,17,1,1)/17,
                          vbasis,b.GRID_CFG,live_transform=SimpleNamespace(at_sites=capture))
    assert seen==[True]
