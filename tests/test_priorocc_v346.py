import torch
from projects.priorocc31 import explanation as law,prevalence


def sample():
    g = torch.Generator().manual_seed(346)
    z = torch.randn(3,360,18,generator=g,dtype=torch.double,requires_grad=True)
    y = torch.randint(0,18,(3,360),generator=g)
    w = torch.rand(3,360,generator=g,dtype=z.dtype)+.1
    cue = torch.rand(3,360,17,generator=g)
    cue[0,:179] = 0
    y[1,:] = 17
    return z,y,w,cue


def test_no_evidence_never_assigns_top_and_free_is_not_an_image_class():
    z,y,w,h = sample()
    for mode,n in [('first',1),('second',2)]:
        use = law.supports(h,mode)
        assert not use[0,:179].any() and not use[:,:,17].any()
        assert (use[1].sum(1)==n).all()


def test_grouped_gradients_and_unobserved_strata():
    z,y,w,h = sample()
    support = law.supports(h,'first')
    loss,a,r = law.loss(z,y,w,support)
    assert a<1.e-10 and r<1.e-8
    loss.backward()
    for m in (support,~support):
        assert (z.grad*m).sum(1).abs().max()<1.e-10
    assert z.grad[1].abs().max()==0. and z.grad.abs().sum()>0.
    q = torch.sin(torch.arange(18))
    alternate,_,_ = law.loss(z.detach()+support*q,y,w,support)
    torch.testing.assert_close(alternate,loss,atol=1.e-9,rtol=0.)


def test_unsplit_matches_original_marginal_profile():
    z,y,w,h = sample()
    loss,a,r = law.loss(z,y,w,law.supports(h,'tight'),48)
    original,error = prevalence.objective(z,y,w,'frame')
    torch.testing.assert_close(original,loss,atol=1.e-10,rtol=0.)
