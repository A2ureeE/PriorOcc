import pytest
import torch
from tools.eval import cross_v260 as trial


def test_corrected_evidence_equivalent_to_unweighting_learned_prior():
    torch.manual_seed(490)
    prior = trial.x.f.Prior()
    img,ray = torch.randn(30,256),torch.randn(30,3)
    z,s = prior.rows(img,ray)
    factor = torch.rand(17)+.05
    expected = z.softmax(1)/factor
    changed,a = trial.adjust_cost(prior,factor.tolist()).rows(img,ray)
    torch.testing.assert_close(changed.softmax(-1),expected/expected.sum(-1,keepdim=True))
    torch.testing.assert_close(s,a)
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        trial.adjust_cost(prior,torch.zeros(17))


def test_variant_rejects_position_tables_and_unsupported_ages():
    assert trial.decode('local-clear-1')==('local','clear',1)
    assert trial.decode('same-adjust-6')==('same','adjust',6)
    for name in ['pixel-self-1','average-balanced-1','same-balanced-9','inverse-future-1']:
        with pytest.raises((ValueError,AssertionError,RuntimeError)):
            trial.decode(name)
