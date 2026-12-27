import numpy as np
import pytest
import torch

from tools.eval import factor_v217 as f, quick_v217 as q


def fixture():
    torch.manual_seed(53)
    n,d,h,w = 6,14,2,4
    xyz = torch.zeros((n,d,h,w,3))
    xyz[...,2] = .7 - torch.arange(d)[None,:,None,None]*.8
    xyz[...,0] = torch.arange(d)[None,:,None,None]*.4
    xyz[...,1] = torch.tensor([-40.1,0.,20.,40.1])
    xyz[0,:,0,0,2] = 1.
    xyz[1,:,0,1,2] = torch.arange(d)-1.2
    xyz[2,:,:,2,0] = -40.5
    p = torch.randn(n,d,h,w).softmax(1)
    x = torch.randn(n,3,h,w)
    return xyz,p,x,torch.rand(n,h,w),torch.rand(n,h,1)


def test_fixed_budget_and_positions():
    data = f.Case(*fixture())
    policies = {m:data.policy(m) for m in f.MODES}
    table = np.stack([data.describe(v) for v in policies.values()])
    f.checks(table,list(policies))
    for name in ('ray_scale','ray_restore'):
        y = policies[name].low_weights
        old = data.top if name=='ray_scale' else data.original
        merge = lambda x: torch.zeros(len(data.a.plan.count)).index_add_(0,data.rays,x)
        torch.testing.assert_close(merge(y),merge(old))
    for name in ('low_scale','group_scale','ray_scale','all_scale'):
        assert (policies[name].low_weights>0).all()
    for name in ('fix_ground','fix_other','low_restore','ray_restore','all_restore'):
        assert torch.equal(policies[name].low_weights>0,data.keep)
    torch.testing.assert_close(policies['fix_ground'].low_weights+policies['fix_other'].low_weights,
                               data.adjusted+data.top)
    table[0,2] += 1.
    with pytest.raises(ValueError,match='partitions'):
        f.checks(table,list(policies))


@pytest.mark.parametrize('name',q.MODES)
def test_quick_project_and_batched_rates_match_separate_sums(name):
    xyz,p,v,g,row = fixture()
    data = f.Case(xyz,p,v,g,row)
    ref = data.a.base if name=='drop' else data.bev(name,data.policy(name))
    use = [torch.cat([x,x],0) for x in (xyz,p,v,g)]
    use[1].requires_grad_()
    use[2].requires_grad_()
    actual = q.project(*use[:3],name,use[3])
    torch.testing.assert_close(actual,ref.repeat(2,1,1,1),rtol=1.e-5,atol=2.e-6)
    dp,dx = torch.autograd.grad(actual.square().mean(),use[1:3])
    assert torch.isfinite(dp).all() and torch.isfinite(dx).all()
    assert (dp!=0).any() and (dx!=0).any()
    if name in f.low.MODES:
        torch.testing.assert_close(ref,data.a.apply(name).bev)


def test_choose_masks_invalid_highest_probabilities_and_cannot_drop_valid_physical_depth():
    valid = torch.tensor([False,True,True,True,True,False])[None,:,None,None]
    below = torch.tensor([True,False,True,True,True,True])[None,:,None,None]
    p = torch.tensor([.4,.02,.03,.01,.04,.5])[None,:,None,None]
    actual = q.choose(valid,below,p,'top2',None)
    assert actual.flatten().tolist()==[False,True,True,False,True,False]
    with pytest.raises(ValueError,match='ground'):
        q.choose(valid,below,p,'other',None)


def test_zeros_and_repeated_probabilities():
    xyz,p,x,g,row = fixture()
    p[:] = 0.
    # Index zero is below the floor on the single upward-pointing synthetic ray.
    p[:,1] = 1.
    assert (p*f.low.lower(xyz)).sum()==0
    case = f.Case(xyz,p,x,g,row)
    for name in f.MODES:
        out = case.bev(name,case.policy(name))
        torch.testing.assert_close(out,case.a.native)
    p[:] = 1./p.size(1)
    valid = f.low.lower(xyz)
    select = q.choose(valid,valid,p,'top2',None)
    assert torch.equal(select.sum(1),valid.sum(1).clamp_max(2))
    assert not (select & ~valid).any()


def test_range_support_and_output_counts():
    rng = np.random.default_rng(21)
    shape = (200,200,2)
    pred = rng.integers(0,18,size=(2,*shape),dtype=np.uint8)
    targets = [(rng.integers(0,18,size=shape,dtype=np.uint8),rng.random(shape)>.35) for _ in range(5)]
    poses = np.tile(np.eye(3),(5,1,1))
    poses[:,0,2] = np.arange(5)*1.2
    a,b = f.ranged(pred,targets,poses)
    expected,hidden = f.run.score(pred,targets,poses)
    np.testing.assert_array_equal(a.sum(2),expected)
    np.testing.assert_array_equal(b,hidden)
    assert np.all(a.sum((-1,-2))>0)
    torch.testing.assert_close(f.near(torch.arange(40000)),
                               torch.tensor(f.distances((200,200,1)) < 2))
