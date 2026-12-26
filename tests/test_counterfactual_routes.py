import pytest
import torch
from tools.eval import forecast_counterfactual as cf


def macro(y,pred):
    # Independent implementation using the complete confusion matrix.
    a = torch.bincount(y*18+pred,minlength=18*18).reshape(18,18).double()
    tp = a.diag()
    return (tp/(a.sum(0)+a.sum(1)-tp).clamp_min(1.))[:17].mean()


def test_exchange_values_are_exact_for_every_possible_replacement():
    label = torch.tensor([0,1,11,17,7,10,8,9,4,16,4,4,8])
    pred = torch.tensor([17,0,11,5,7,17,7,17,4,4,17,4,8])
    expected = cf.utilities(pred,label,torch.float64)
    for i in range(len(pred)):
        t = pred.clone()
        t[i]=17
        base = macro(label,t)
        for j in range(18):
            t[i] = j
            torch.testing.assert_close(macro(label,t)-base,expected[i,j],rtol=0.,atol=1.e-15)


def test_coupled_argmax_preserves_free_and_nonempty_winners_including_ties():
    gen = torch.Generator().manual_seed(271)
    a,b = torch.rand(2,150,18,generator=gen)
    a[:5,-1] = a[:5,:17].amax(1)
    b[6:9,:17] = 0.
    a[10:13,17] = 2.
    p = cf.policy(a,b)
    truth = b[:,:17].argmax(1).masked_fill(a.argmax(1)==17,17)
    assert torch.equal(truth,p.argmax(1))
    torch.testing.assert_close(p.sum(1),torch.ones(len(a)))
    with pytest.raises(ValueError):
        cf.policy(a,b[:1])


def test_swap_is_zero_for_perfect_hard_predictions_and_sane_if_absent():
    y = torch.arange(18)
    p = torch.eye(18)
    assert cf.exchange_loss(p,y)==0 and cf.soft_overlap(p,y)==0
    assert cf.exchange_loss(p[:4],torch.full((4,),17))==0.
    with pytest.raises(ValueError):
        cf.utilities(y,y[:,None])


@pytest.mark.parametrize('mode',cf.MODES)
def test_each_trained_route_has_gradients_and_round_trips_to_the_deployed_kernel_input(mode):
    head = cf.JointReadout(mode)
    x = torch.rand(154,6,18)
    x[:7,1::2] = 0.
    t = torch.randint(0,18,(154,))
    loss = head(x,4,t)
    assert torch.isfinite(loss)
    loss.backward()
    for p in head.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    name,data = next(iter(head.routes().items()))
    g = cf.paths.PathHead.restore(name,data)
    if mode=='single':
        p = head.semantic(x,4)
    else:
        p = cf.policy(head.geometry(x,4),head.semantic(x,4))
    assert torch.equal(g.decide(x,4),p.argmax(1))


def test_fit_does_not_depend_on_whether_other_modes_are_trained():
    torch.manual_seed(41)
    data = [(torch.rand(72,6,18),torch.randint(0,18,(72,))) for _ in range(5)]
    a,_ = cf.fit(data,2,2,['independent','coupled','exchange'])
    b,_ = cf.fit(data,2,2,['exchange'])
    torch.testing.assert_close(a['exchange'].state_dict(),b['exchange'].state_dict(),rtol=0,atol=0)
