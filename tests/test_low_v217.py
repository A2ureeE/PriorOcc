import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import evaluate_v217 as runner, low_v217 as low, prior_v217 as prior


def test_fit_does_not_even_use_holdout_feature_statistics():
    random = np.random.default_rng(42)
    bank = {}
    for fold in range(3):
        x = np.column_stack((random.normal(size=(50,5)),np.ones(50)))
        y = (x[:,1]>0).astype(float)
        bank[fold] = [x.T@x,x.T@y,np.full(96,50),np.zeros(96)]
    old = prior.solve(bank,2)
    bank[2] = [np.full_like(v,100) for v in bank[2]]
    after = prior.solve(bank,2)
    for a,b in zip(old,after):
        assert np.array_equal(a,b)
    with pytest.raises(ValueError):
        prior.solve({2:bank[2]},2)


def test_cross_fit_linear_readout_has_no_target_arguments():
    x = torch.randn(6,256,16,44)
    weight = torch.zeros(257)
    weight[7],weight[-1] = .7,.2
    assert torch.allclose(prior.predict(x,weight),(.7*x[:,7]+.2).clamp(0,1))
    with pytest.raises(ValueError):
        prior.predict(x[:1],weight)


def test_greedy_site_allocation_is_the_exact_bounded_per_ray_distortion_minimum():
    values = torch.tensor([[.15,.13,.10,.08],[.6,.2,.1,.08],[.45,.35,0.,0.]],dtype=torch.double)
    total = values.sum(1)
    count = torch.tensor([4,4,2])
    energy = torch.tensor([1.,2.,.2],dtype=torch.double)
    delta = low.slopes(values,total)
    assert (delta[:,1:] <= delta[:,:-1]).all()

    def energy_cost(i,k):
        residual = values[i,k:]
        return float(energy[i]*(residual.square().sum()+residual.sum()**2/k))

    for i in range(len(values)):
        for k in range(1,int(count[i])):
            assert energy_cost(i,k)-energy_cost(i,k+1)==pytest.approx(float(delta[i,k-1]*energy[i]))

    def overall(counts):
        return sum(energy_cost(i,k) for i,k in enumerate(counts))

    choices = (range(1,int(c)+1) for c in count)
    optimum = min(overall(ks) for ks in itertools.product(*choices) if sum(ks)==6)
    selected = low.allocation(values,total,count,energy).tolist()
    assert sum(selected)==6 and overall(selected)==pytest.approx(optimum)


def fixture():
    torch.manual_seed(6)
    xyz = torch.zeros(6,10,2,4,3)
    xyz[...,0] = torch.arange(10)[None,:,None,None]*.4
    xyz[...,1] = torch.arange(4)[None,None,None,:]*.4
    xyz[...,2] = 1.-torch.arange(10)[None,:,None,None]*.8
    xyz[0,:,0,0,2] = 1.
    xyz[1,:,0,0,2] = -.5
    xyz[2,:,0,0,2] = torch.arange(10).flip(0)*1.-1.1
    xyz[3,:,:,0,0] = -40.1
    xyz[4,:,:,2,1] = -40.5
    p = torch.randn(6,10,2,4).softmax(1)
    x = torch.randn(6,3,2,4)
    ground = torch.rand(6,2,4)
    row = torch.rand(6,2,1)
    return xyz,p,x,ground,row


def test_physical_and_extra_sites_partition_even_at_xy_lower_edge():
    xyz,p,x,g,y = fixture()
    a = low.Audit(xyz,p,x,g,y)
    both = low.space.locations(xyz)
    valid = low.space.locations(xyz,floor_z=True)
    assert torch.equal(valid.depth,a.inside.depth)
    assert len(both.depth) == len(a.inside.depth)+len(a.below.depth)
    assert len(a.below.depth)>0
    torch.testing.assert_close(a.native,a.base+a.tail)
    torch.testing.assert_close(low.one_pass(xyz,p,x,'drop'),a.base)
    for left,right in [('gap','covered'),('ground','other')]:
        s,t = a.apply(left),a.apply(right)
        assert not (s.assigned & t.assigned).any()
        assert torch.equal(s.assigned | t.assigned,a.low)
        torch.testing.assert_close(s.bev+t.bev-2*a.base,a.tail,atol=2.e-6,rtol=1.e-5)


def test_reverse_preserves_every_ray_and_is_an_involution():
    xyz,p,*_ = fixture()
    active = low.lower(xyz)
    r = low.reverse(p*active,active)
    torch.testing.assert_close(r.sum(1),(p*active).sum(1))
    assert torch.equal(low.reverse(r,active),p*active)


@pytest.mark.parametrize('mode',low.SPARSE)
def test_sparse_and_direct_paths_match_and_support_backward(mode):
    xyz,p,x,g,y = fixture()
    p,x = p.requires_grad_(),x.requires_grad_()
    a = low.Audit(xyz,p,x,g,y)
    packed = a.apply(mode)
    expected = low.one_pass(xyz,p,x,mode,g,y)
    torch.testing.assert_close(packed.bev,expected)
    assert packed.assigned.sum()==a.plan.count.clamp_max(2).sum()
    assert not (packed.assigned & ~a.low).any()
    assert not ((packed.weights!=0) & ~packed.assigned).any()
    if mode != 'top2':
        torch.testing.assert_close(packed.weights.sum(1),(p*a.low).sum(1))
    else:
        assert packed.weights.sum() < (p*a.low).sum()
    dp,dx = torch.autograd.grad(expected.square().sum(),(p,x))
    assert torch.isfinite(dp).all() and torch.isfinite(dx).all()
    assert dp.abs().sum()>0 and dx.abs().sum()>0


def test_equal_mass_and_sparse_cost_controls():
    x = low.Audit(*fixture())
    values = []
    for mode in low.MODES:
        result = x.apply(mode)
        values.append((x.metrics(result),result.sites,len(x.inside.depth)+len(x.below.depth),len(x.below.depth)))
    metrics = dict(zip(low.MODES,runner.metrics(values,'cpu')))
    runner.check_values(metrics)
    assert metrics['energy']['l2_per_ray'] <= metrics['two']['l2_per_ray']+1.e-5
    for k in ('energy','two','semantic','anti','shift','row'):
        assert metrics[k]['sites']==metrics['top2']['sites']
    metrics['energy']['sites'] += 1
    with pytest.raises(ValueError,match='budget'):
        runner.check_values(metrics)


def test_score_uses_the_same_rigid_warp_as_v207_and_excludes_outside_from_unseen():
    rng = np.random.default_rng(217)
    shape = (20,20,4)
    pred = rng.integers(0,18,size=(3,*shape),dtype=np.uint8)
    now = rng.random(shape)>.45
    targets = [(rng.integers(0,18,size=shape,dtype=np.uint8),
                now if i==0 else rng.random(shape)>.2) for i in range(5)]
    motion = np.tile(np.eye(3),(5,1,1))
    motion[:,0,2] = np.arange(5)*1.1
    full,new = runner.score(pred,targets,motion)
    for i,y in enumerate(pred):
        for j,(target,valid) in enumerate(targets):
            x = runner.forecast.warp(y,motion[j])
            expected = runner.stream.protocol['histogram'](x,target,valid)
            np.testing.assert_array_equal(expected,full[i,j])
            if j:
                unseen = valid & runner.forecast.warp(~now,motion[j],fill=False)
                alt = runner.stream.protocol['histogram'](x,target,unseen)
                np.testing.assert_array_equal(alt,new[i,j-1])


def test_per_scene_preview_is_fixed_and_balanced():
    dataset = SimpleNamespace(scenes=['a']*7+['b']*6,ordered_scenes=['a','b'])
    assert runner.samples(dataset,1)==[3,10]
    assert len(set(runner.samples(dataset,5)))==10
    with pytest.raises(ValueError):
        runner.samples(dataset,7)
