import pytest
import torch

from tools.eval import fit_arrival as fa


def test_margin_uses_winner_and_not_total_mass_and_has_same_conditional_classes():
    logits = torch.zeros(1,18)
    logits[0,17] = .5
    ordinary = fa.training_distribution(logits,'pillar_time')
    assert ordinary[0,17]<.5
    for mode in fa.ah.MARGIN_MODES:
        p = fa.training_distribution(logits,mode)
        torch.testing.assert_close(p.sum(-1),torch.ones(1))
        assert p[0,17]>.5
        torch.testing.assert_close(p[:,:17]/(1.-p[:,17:]),logits[:,:17].softmax(-1))
        torch.testing.assert_close(fa.training_distribution(logits+10,mode),p)
    with pytest.raises(ValueError):
        fa.training_distribution(logits,'unknown')


def test_detached_keeps_the_score_but_only_updates_the_gate_directly():
    torch.manual_seed(670)
    scores = torch.randn(2,5,13,18,requires_grad=True)
    x,y = (fa.training_distribution(scores,k) for k in fa.ah.MARGIN_MODES)
    torch.testing.assert_close(x,y)
    direct,detached = (torch.autograd.grad(p[...,17].sum(),scores)[0] for p in (x,y))
    torch.testing.assert_close(direct[...,17],detached[...,17])
    assert not detached[...,:17].any() and direct[...,:17].abs().sum()>0
    y = torch.randint(0,18,(2,5,13))
    for mode in fa.ah.MARGIN_MODES:
        g = torch.autograd.grad(fa.objective(scores,y,mode),scores)[0]
        assert g.isfinite().all() and g[...,:17].abs().sum()>0 and g[...,17].abs().sum()>0


def test_margin_keeps_original_time_model_at_inference():
    torch.manual_seed(17)
    head = fa.ah.Update('pillar_time')
    with torch.no_grad():
        head.head[-1].weight.normal_()
    record = dict(base=fa.fp.PathHead('dual').record(),update=head.record())
    obs = torch.randn(2,7,8,130)
    for mode in fa.ah.MARGIN_MODES:
        restored = fa.fp.PathHead.restore(mode,record).eval()
        torch.testing.assert_close(restored.update(obs),head.eval()(obs),atol=0,rtol=0)
