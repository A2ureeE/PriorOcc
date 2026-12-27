import pytest
import torch
from torch.nn import functional as F
from projects.priorocc31 import conditional as law


def test_marginals_are_independently_selectable():
    rng = torch.Generator().manual_seed(327)
    role = F.one_hot(torch.arange(17)%3,3).float()
    x = torch.randn(2,31,18,generator=rng)
    delta = torch.randn(2,31,17,generator=rng)
    factors = law.parts(x,delta,role)
    base = x.softmax(-1)
    new = (x+F.pad(delta,(0,1))).softmax(-1)

    def marginals(prob):
        group = prob[...,:17] @ role
        present = group.sum(-1,keepdim=True)
        return present,group/present,prob[...,:17]/(group @ role.T)

    for i in range(8):
        out = law.mix(factors,i)
        assert torch.allclose(out.sum(-1),torch.ones_like(out[...,0]))
        for j,actual in enumerate(marginals(out)):
            wanted = marginals(new if i&(1<<j) else base)[j]
            torch.testing.assert_close(actual,wanted,atol=6.e-7,rtol=2.e-6)
    torch.testing.assert_close(law.mix(factors,7),new,atol=5.e-7,rtol=1.e-6)


def test_no_evidence_and_saturated_rays():
    x = torch.zeros(8,18)
    x[0,17] = 200.
    x[1,3] = 200.
    role = F.one_hot(torch.arange(17)%3,3).float()
    terms = law.parts(x,torch.zeros_like(x[:,:17]),role)
    for i in range(8):
        torch.testing.assert_close(law.mix(terms,i),x.softmax(1))
    with pytest.raises(ValueError):
        law.mix(terms,9)


def test_credit_conservation_and_interactions():
    score = [float(i&1)+2.*bool(i&2)+4.*bool(i&4)+6.*(i==7) for i in range(8)]
    assert law.decompose(score)==pytest.approx([3.,4.,6.])
    with pytest.raises(ValueError):
        law.decompose(score[:4])
