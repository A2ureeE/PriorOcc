import torch
from tools.eval import boundary_v287 as region
from tools.eval import trace_v245 as trace


def setup():
    rng = torch.Generator().manual_seed(38)
    p = torch.randn((6,8,4,18),generator=rng).softmax(-1)
    cue = torch.rand((24,20),generator=rng).half()
    cue[2,:] = 0.
    model = trace.Evidence('only_prior')
    with torch.no_grad():
        model.weight.copy_(torch.randn((6,4),generator=rng))
    return p,cue,model


def test_index_registration_and_subcells():
    # Each index is physical X, Y, Z, even with no active prior.
    flat = torch.arange(640000)
    group = region.old.group(flat.reshape(200,200,16,1))[:,:,0]
    parent = trace.compact(group,2)
    torch.testing.assert_close(parent,torch.arange(80000)[:,None].expand_as(parent))
    torch.testing.assert_close(group.flip(1),group+torch.tensor([3217,3215,3185,3183,-3183,-3185,-3215,-3217]))
    torch.testing.assert_close(group.reshape(-1,4,2).flip(2).reshape_as(group),group^1)


def test_methods_produce_probabilities_and_preserve_unsupported_cells():
    p,cue,mod = setup()
    with torch.no_grad():
        result = {key:v for key,_,v in region.process(p,cue,[mod],True)}
        assert tuple(result)==region.METHODS
        for name,v in result.items():
            torch.testing.assert_close(region.old.group(v)[2],region.old.group(p.half())[2])
        for key in ['transport','flip']:
            original = region.old.render(p,cue,key)
            torch.testing.assert_close(result[key],mod(p,original).half())


def test_marginal_reduces_error_and_keeps_uniform_cells():
    p,cue,mod = setup()
    p = region.old.group(p)
    p[0] = p[0].mean(0)
    with torch.no_grad():
        repeated = mod(p,cue[:,None].expand(-1,8,-1))
        goal = mod(p.mean(1),cue)
        fitted = region.marginal(p,repeated,cue,mod)
        torch.testing.assert_close(fitted[0],repeated[0])
        def kl(q):
            return torch.nn.functional.kl_div(q.mean(1).log(),goal,reduction='sum')
        assert kl(fitted)<kl(repeated)


def test_zero_vacancy_and_certain_cells():
    p,cue,mod = setup()
    p.zero_()
    p[...,1] = 1.
    with torch.no_grad():
        for _,_,v in region.process(p,cue,[mod],True):
            torch.testing.assert_close(v,p.half())
