from types import SimpleNamespace
import pytest
import torch
from tools.eval import cross_v281 as f


def test_held_camera_identity_and_uniform_prior():
    g = torch.Generator().manual_seed(281)
    z = torch.randn(4224,17,generator=g)
    a = torch.rand(4224,88,generator=g)
    q,b,m = f.field(z,a,'uniform')
    torch.testing.assert_close(q.softmax(1),torch.full_like(q,1./17.))
    assert m=='independent' and torch.all(b==.5)
    for arm in ('m1','low','appearance','backwards','uncoupled'):
        p,c,kind = f.field(z,a,arm)
        assert p is z and c is a
        assert kind=={'uncoupled':'independent','backwards':'reverse'}.get(arm,'paired')


def test_spatial_controls_preserve_each_camera_marginal():
    rng = torch.Generator().manual_seed(281)
    z = torch.randn(4224,17,generator=rng)
    a = torch.rand(4224,88,generator=rng)
    for method in ('scramble','global'):
        v,w,m = f.field(z,a,method)
        assert m=='paired' and not torch.equal(z,v) and not torch.equal(a,w)
        for u,r in ((v.softmax(1),z.softmax(1)),(w,a)):
            torch.testing.assert_close(u.view(6,704,-1).mean(1),r.view(6,704,-1).mean(1))
            if method=='global':
                x = u.view(6,704,-1)
                assert torch.equal(x,x[:,:1].expand_as(x))
        if method=='scramble':
            v,w,_ = f.field(v,w,method)
            assert torch.equal(v,z) and torch.equal(w,a)
    with pytest.raises(ValueError):
        f.field(z,a,'misspelled')


def test_public_clock_does_not_mutate_matched_controls():
    obj = SimpleNamespace(geometry=dict(lidar=object(),public=object(),prev2cur=object()),features=object())
    actual = f.same_clock(obj,True)
    assert actual.geometry['lidar'] is obj.geometry['public']
    assert actual.features is obj.features and actual.geometry['prev2cur'] is obj.geometry['prev2cur']
    assert actual.geometry['lidar'] is not obj.geometry['lidar']
    assert f.same_clock(obj) is obj
