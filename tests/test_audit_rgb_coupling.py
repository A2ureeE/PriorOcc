import pytest
import torch

from tools.eval.audit_rgb_coupling import midpoint,projected,intervene
from tools.eval.audit_live_pairing import marginal


def test_ray_depth_uses_weights_and_respects_empty_pixels():
    p = torch.tensor([.2,.4,.9,.1,.1,.5])
    g = torch.tensor([4,1,3,4,1,4])
    u = midpoint(p,g,8)
    expected = torch.tensor([-.75,-.2,0.,-.375,.8,.375])
    torch.testing.assert_close(u,expected,atol=2.e-7,rtol=0.)
    assert midpoint(p[:0],g[:0],8).numel()==0


@pytest.mark.parametrize('n',[1,120,92000])
def test_both_orientations_keep_every_ray_class_budget_and_depth(n):
    gen = torch.Generator().manual_seed(142)
    p = torch.rand(n,generator=gen)+.001
    q = (4*torch.randn(n,17,generator=gen)).softmax(1)
    g = torch.randint(4200,(n,),generator=gen)
    pos,neg = [projected(q,p,g,4300,d) for d in (1,-1)]
    def pools(x):
        return x.new_zeros(4300,17).index_add_(0,g,x*p[:,None])
    for z in (pos,neg):
        assert z.min()>=0 and z.max()<=1.000001
        torch.testing.assert_close(z.sum(1),torch.ones(n),rtol=0,atol=2.e-6)
        torch.testing.assert_close(pools(z),pools(q),rtol=1e-6,atol=1.e-6)
    torch.testing.assert_close(.5*(pos+neg),marginal(q,p,g,4300))
    if n>1:
        assert not torch.equal(pos,neg)


def test_depth_sign_and_uninformative_rays():
    q = torch.tensor([[.9,.1],[.1,.9],[.3,.7],[.3,.7]])
    g = torch.tensor([0,0,1,1])
    p = torch.full((4,),.5)
    up,down = [intervene(k,q,p,g,704,None,0) for k in ('rank','reverse')]
    assert up[0,0]>.5>down[0,0] and up[1,0]<.5<down[1,0]
    for z in (up,down):
        torch.testing.assert_close(q[2:],z[2:])


def test_row_controls_keep_camera_boundaries():
    q = torch.eye(4)
    g = torch.tensor([3,43,44,704])
    p = torch.tensor([.25,.75,.5,.8])
    avg = intervene('row',q,p,g,1408,None,0)
    torch.testing.assert_close(avg[0],p.new_tensor([.25,.75,0.,0.]))
    torch.testing.assert_close(avg[1],avg[0])
    torch.testing.assert_close(avg[2:],q[2:])
    with pytest.raises(ValueError):
        intervene('row',q,p,g,705,None,0)
