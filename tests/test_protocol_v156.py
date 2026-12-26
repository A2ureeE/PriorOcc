import pytest
import torch

from tools.eval import protocol_v156 as sampler, fit_prior_decisions as decisions


def test_budget_keeps_rare_class_and_caps_small_strata():
    n = torch.tensor([[3,0,2,6,25,105],[1,1,0,0,0,10],[3,4,0,1,2,2]])
    k = sampler.quotas(n,12)
    assert torch.equal(k.sum(1),torch.tensor([12,12,12]))
    assert torch.equal(k>0,n>0)
    assert torch.all(k<=n)
    assert torch.equal(k[1:],n[1:])
    assert k[0,-1] < 9
    for bad in (2,13):
        with pytest.raises(ValueError):
            sampler.quotas(n,bad)


def test_cumulative_rounding_always_respects_finite_population():
    rng = torch.Generator().manual_seed(56)
    n = torch.randint(0,38,(400,18),generator=rng).square()
    n[:,17] += 4096
    n[::2,2:8] = 0
    n[::5,:3] = 1
    for q in [18,19,400,4096]:
        k = sampler.quotas(n,q)
        assert torch.equal(k>0,n>0)
        assert torch.all((k>=0)&(k<=n))
        assert (k.sum(1)==q).all()


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_sample_indices_and_inverse_probabilities(device):
    gt = torch.tensor([1,4,2,4,6,255,1,17,17,4,1,4,1,1,18]+[17]*65,
                      device=device,dtype=torch.uint8).view(1,1,4,5,4).expand(3,5,-1,-1,-1)
    mask = torch.ones_like(gt,dtype=torch.bool)
    mask[0,:,0,0,0] = False
    gen = torch.Generator(device=device).manual_seed(6)
    ids,w = sampler.draw(gt,mask,16,generator=gen)
    assert ids.shape==w.shape==(3,5,16)
    assert (ids.sort(2).values.diff(dim=2)>0).all()
    assert torch.isfinite(w).all() and (w>0).all()
    assert mask.flatten(2).gather(2,ids).all()
    seen = gt.flatten(2).gather(2,ids)
    assert (seen<18).all()
    for label in (1,2,4,6,17):
        mass = ((gt==label)&mask).flatten(2).sum(2)
        torch.testing.assert_close(((seen==label)*w).sum(2),mass.float())
    gen.manual_seed(6)
    assert torch.equal(ids,sampler.draw(gt,mask,16,generator=gen)[0])
    with pytest.raises(ValueError):
        sampler.draw(gt,mask,79)


def test_weighted_winner_matches_unit_weight_objective_and_both_gradients():
    torch.manual_seed(1)
    logits = torch.randn(2,61,18,requires_grad=True,dtype=torch.float64)
    y = torch.arange(61)%18
    for w in (torch.ones_like(y,dtype=torch.float64),
              torch.tensor([1,2,3,4,5]*12+[1],dtype=torch.float64)):
        rep = w.long()
        dual,flux = logits.softmax(-1)
        # The same test covers likelihood normalization and raw voxel counts.
        ref = decisions.routed_loss(flux.repeat_interleave(rep,dim=0),
                                    dual.repeat_interleave(rep,dim=0),y.repeat_interleave(rep),'winner')
        calc = .5*(sampler.semantic_loss(flux,y,w)+sampler.occupied_loss(dual,flux,y,w))
        torch.testing.assert_close(ref,calc)
        a = torch.autograd.grad(ref,logits,retain_graph=True)[0]
        b = torch.autograd.grad(calc,logits)[0]
        torch.testing.assert_close(a,b)


def test_constant_logits_produce_population_loss_even_with_rare_sites():
    gt = torch.tensor([4]*3+[7]*2+[17]*100,dtype=torch.uint8).view(1,1,-1)
    y = gt.flatten().long()
    rand = torch.Generator().manual_seed(156)
    p = torch.rand(18,18,dtype=torch.float64,generator=rand).softmax(1)
    s = p.flip(1)
    ids,w = sampler.draw(gt,torch.ones_like(gt,dtype=torch.bool),20,generator=rand)
    sampled = y[ids.flatten()]
    w = w.double().flatten()
    full = decisions.routed_loss(p[y],s[y],y,'winner')
    part = .5*(sampler.semantic_loss(p[sampled],sampled,w)
               +sampler.occupied_loss(s[sampled],p[sampled],sampled,w))
    torch.testing.assert_close(full,part,atol=1.e-6,rtol=1.e-6)
