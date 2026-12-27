"""Evidence locality and signed depth assignment on controlled ray distributions."""
import pytest
import torch
from tools.eval import context_v194 as c


def test_context_cannot_copy_its_own_input_and_respects_view_and_row():
    x = torch.zeros(12,17,16,44)
    x[8,4,7,20] = 43
    y = c.mean_others(x)
    assert y.sum()==43 and y[8,4,7,20]==0
    assert y[8,4,7].count_nonzero()==43
    s = torch.cat([x,x],1)
    assert torch.equal(c.split(s,'row_shift')[1],y.roll(8,2))
    assert torch.equal(c.split(s,'row_near')[1],y)
    with pytest.raises(ValueError):
        c.split(x,'row_near')


def test_depth_expectation_cancels_for_peaks_flat_and_single_bin():
    p = torch.randn(4,88,2,3,dtype=torch.float64).softmax(1)
    p[0] = 0.
    p[0,11] = 1.
    p[1] = 1/88
    p.requires_grad_()
    r = c.centred_depth(p)
    assert not r.requires_grad and r.abs().max()<=1.
    assert ((r*p).sum(1)).abs().max()<1.e-12
    assert r[0,11].count_nonzero()==0
    assert ((r[:,1:]-r[:,:-1])>=-1.e-12).all()


@pytest.mark.parametrize('gain',[1.5,-1.5,.0])
def test_signed_conditionals_match_explicit_unrolled_logits_and_gradients(gain):
    torch.manual_seed(177)
    g = torch.tensor(gain,requires_grad=True)
    p = torch.randn(2,5,2,3).softmax(1)
    sv = torch.randn(2,17,2,3)
    u = torch.randn(60,2)
    v = torch.randn(12,2,17)
    scores = torch.randn(2,34,2,3,requires_grad=True)
    use = (p,sv,None,u,v)
    indices = torch.arange(60)
    pixels = (indices//30)*6+indices%6
    original = (sv.movedim(1,-1).reshape(12,17)[pixels]+
                g*(u[:,:,None]*v[pixels]).sum(1))
    answers = {}
    for mode in ('row_far','row_near','row_shift','row_flat'):
        dp,anchor,_,left,right = c.combine(use,scores,mode,g)
        assert dp is p
        answers[mode] = (anchor.movedim(1,-1).reshape(12,17)[pixels]+
                         g*(left[:,:,None]*right[pixels]).sum(1))
        sign = {'row_far':1,'row_near':-1,'row_shift':1,'row_flat':0}[mode]
        rank = c.centred_depth(p).flatten()[:,None]
        local,row = [x.movedim(1,-1).reshape(12,17)[pixels] for x in c.split(scores,mode)]
        expected = original+local+(1+sign*rank*min(abs(gain)/.5,1))*row
        torch.testing.assert_close(answers[mode],expected)
        d1,d2 = torch.autograd.grad(answers[mode].square().mean(),(scores,g),retain_graph=True)
        assert d1.isfinite().all() and d1.norm()>0 and d2.isfinite()
    torch.testing.assert_close((answers['row_far']+answers['row_near'])/2,answers['row_flat'])


def test_local_starts_with_no_change():
    model = c.CameraPrior(False)
    assert model.weight.numel()==4352
    s = torch.randn(6,17,16,44)
    dp = torch.randn(6,88,16,44).softmax(1)
    u,v = torch.ones(6,2),torch.zeros(2,17)
    _,a,_,l,r = model(torch.randn(6,256,16,44),(dp,s,None,u,v),'local_rgb',torch.tensor(1.5))
    assert torch.equal(a,s) and l is u and r is v
    a.square().mean().backward()
    assert model.weight.grad.norm()>0
