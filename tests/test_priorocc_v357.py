import torch
import pytest
from projects.priorocc31.contrast import contrast


def test_local_contrast_ignores_shared_row_bias_but_keeps_geometry_query():
    rng = torch.Generator().manual_seed(357)
    x = torch.randn(6,16,44,102,generator=rng,dtype=torch.float64)
    shift = torch.randn(6,16,1,102,generator=rng,dtype=torch.float64)
    one = contrast(x.view(-1,102))
    two = contrast((x+shift).view(-1,102))
    torch.testing.assert_close(one['contrast'],two['contrast'])
    torch.testing.assert_close(one['contrast']+one['context'],x.view(-1,102))
    original = x[2,7].view(44,6,17)
    q = torch.rand(6,generator=rng,dtype=x.dtype)
    logits = torch.einsum('ijk,j->ik',original,q)
    actual = one['contrast'].view(6,16,44,6,17)[2,7,0]
    torch.testing.assert_close(q@actual,logits[0]-logits[1:].mean(0))


def test_own_column_never_leaks_into_context():
    x = torch.zeros(4224,102)
    x[55,0] = 43.
    c = contrast(x)
    assert c['context'][55,0]==0.
    assert c['context'][43,0]==0. and c['context'][88,0]==0.
    assert c['context'][:,0].sum()==43.
    assert c['sharpen'][55,0]==86.
    with pytest.raises(ValueError):
        contrast(x[:704])
