import pytest
import torch

from tools.eval import space_v189 as v


def test_nested_orthogonal_spaces():
    g = torch.Generator().manual_seed(189)
    weights = torch.randn(152,256,1,1,generator=g)
    u = v.basis(weights)
    torch.testing.assert_close(u.T@u,torch.eye(256),atol=1e-6,rtol=1e-5)
    mat = weights.flatten(1)
    assert (mat@u[:,152:]).abs().max()<1e-5
    assert (mat[88:]@u[:,64:]).abs().max()<1e-5
    with pytest.raises(ValueError):
        v.basis(torch.zeros_like(weights))


def test_pair_swap_preserves_target_but_reverses_association():
    c = torch.tensor([[1,3,-1],[5,3,-1],[-1,-1,-1],[-1,-1,-1]])
    d = torch.tensor([[0,5,0],[87,20,0],[6,4,0],[8,4,0]])
    y,live = v.labels(c,d)
    other,_ = v.labels(c,d[[1,0,2,3]])
    assert live.tolist()==[True,True,False]
    torch.testing.assert_close(y[:,:17],other[:,:17])
    torch.testing.assert_close(y[:,17:],-other[:,17:])
    assert y[0,18]==-.25 and y[0,22]==.25
    assert not y[1:,17:].any()


def test_regression_uses_intercept_and_no_labels_as_inputs():
    g = torch.Generator().manual_seed(99)
    x = torch.randn(91,26,generator=g,dtype=torch.float64)
    beta = torch.randn(7,34,generator=g,dtype=x.dtype)
    y = x[:,2:9]@beta+.7
    z = torch.cat([x,y,torch.ones(len(y),1)],dim=1)
    w,b = v.regressor(z.T@z,len(y),(2,9),0.)
    torch.testing.assert_close(w,beta.float())
    torch.testing.assert_close(b,torch.ones(34)*.7)
    q = v.simplex(y)
    assert q.min()>=0
    torch.testing.assert_close(q.sum(1),torch.ones(len(q),dtype=q.dtype))
    torch.testing.assert_close(v.simplex(q),q)
