import torch
import pytest

from projects.priorocc31 import source_credit as credit


def test_direction_is_the_actual_logit_gradient_direction():
    torch.manual_seed(125)
    logits = torch.randn(100,18,requires_grad=True)
    p = logits.softmax(1)
    g = torch.randn_like(p)
    y = torch.randint(0,18,(len(g),))
    y[-1] = 255
    bad,stats = credit.local(p,g,y)
    actual = torch.autograd.grad((p*g).sum(),logits,retain_graph=True)[0]
    best = torch.autograd.grad(torch.nn.functional.cross_entropy(logits,y,ignore_index=255,reduction='sum'),logits)[0]
    assert torch.equal((actual*best).sum(1)<0.,bad)
    assert not bad[-1] and stats[2,0]==1 and stats[2,1]==0 and stats[2,3]==0


def test_removed_gradient_does_not_freeze_the_temporal_head():
    x = torch.tensor([[.2,.7],[.4,.5]],requires_grad=True)
    score = torch.tensor([.5,1.],requires_grad=True)
    loss = (x*score).sum()
    g = torch.autograd.grad(loss,x,retain_graph=True)[0]
    control = credit.remove(x,g,torch.tensor([False,True]))
    assert control.item()==0.
    (loss+control).backward()
    torch.testing.assert_close(x.grad,torch.tensor([[.5,1.],[0.,0.]]))
    torch.testing.assert_close(score.grad,x.detach().sum(0))


def test_corrected_terms_equal_product_of_two_endpoint_probabilities():
    a = torch.full((2,17),1.)
    b = torch.full((2,18),1.)
    b[:,17] = 3.
    w = torch.tensor([1.]*17+[0.])
    occ,cls = credit.terms(a,b,torch.tensor([1,17]),torch.ones(2),w)
    torch.testing.assert_close((occ+cls).neg().exp(),torch.tensor([.25/17,.75]))
    with pytest.raises(ValueError):
        credit.local(a,b,torch.tensor([1,17]))
