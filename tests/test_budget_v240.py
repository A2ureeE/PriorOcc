import torch
from tools.eval import budget_v240 as x


def test_conflict_is_not_a_joint_improvement():
    costs = torch.tensor([[[0.,0.],[-1.,1.],[1.,3.],[2.,.5],[0.,0.],[0.,0.],[0.,0.]]])
    w = x.preferences(costs,'agree')
    assert w[0,0,1]==0 and w[0,1,0]==0
    assert w[0,0,2]==1 and w[0,0,3]==.5 and w[0,2,0]==0
    torch.testing.assert_close(x.preferences(costs+3.,'agree'),w)
    assert x.preferences(costs,'now')[0,1,0]==1.


def test_pairwise_gradient_prefers_lower_cost():
    c = torch.arange(7,dtype=torch.float32)[None,:,None].expand(2,7,2).clone()
    z = torch.zeros((2,7),requires_grad=True)
    v,w = x.objective(z,c,'agree')
    g, = torch.autograd.grad(v/w,z)
    assert g[0,0]<0 and g[0,-1]>0
    torch.testing.assert_close(g.sum(1),torch.zeros(2))
    offset = torch.randn(2,1)
    torch.testing.assert_close(x.objective(z+offset,c,'agree')[0],v)


def test_budget_descriptor_degenerate_rows_and_masking():
    p = torch.randn(17,88).softmax(-1)
    m = p*torch.rand_like(p)
    m[0] = 0
    m[1] = p[1]
    b = p-m
    z = x.describe(torch.randn(17,256),torch.randn(17,3),torch.randn(17,1),p,
                   torch.randn(17,17).softmax(-1),m,b)
    assert z.shape==(17,x.CUES) and torch.isfinite(z).all()
    for kind in x.INPUTS:
        model = x.Allocate(kind)
        torch.nn.init.normal_(model.model[-1].weight)
        slots = model.choose(z,m,b)
        assert slots[0]==0 and slots[1]==8 and slots[2:].max()<8 and slots[2:].min()>0
        torch.testing.assert_close(model(z),model(z+(1-model.mask)*10.))
