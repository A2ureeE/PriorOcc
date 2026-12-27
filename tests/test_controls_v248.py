import torch
from tools.eval import compare_v248 as controls


def test_remove_fine_identity_keeps_three_semantic_marginals():
    z = torch.randn(4224,17)
    a = torch.rand(4224,88)
    clear,b = controls.intervene(z,a,'within')
    assert a is b
    for value in [0,1,2]:
        select = torch.tensor(controls.tr.GROUP[:17])==value
        torch.testing.assert_close(z.softmax(1)[:,select].sum(1),clear.softmax(1)[:,select].sum(1))
        p = clear.softmax(1)[:,select]
        torch.testing.assert_close(p,p[:,0,None].expand_as(p))


def test_misregistration_is_an_involution():
    z = torch.randn(4224,17)
    a = torch.rand(4224,88)
    for kind in ('roll','camera'):
        x,y = controls.intervene(z,a,kind)
        assert not torch.equal(x,z) and not torch.equal(y,a)
        s,k = controls.intervene(x,y,kind)
        torch.testing.assert_close(z,s)
        torch.testing.assert_close(a,k)


def test_uniform_label_with_no_order_preserves_occupancy():
    p = torch.rand(12,88)
    z,a = controls.intervene(torch.randn(12,17),torch.rand(12,88),'uniform')
    active = p>.1
    plan = controls.o.assign(p,active,a,z)
    assert plan.delta.count_nonzero()==0
    torch.testing.assert_close(plan.mass,p*active)
    torch.testing.assert_close(plan.classes,torch.ones_like(z)/17.)
