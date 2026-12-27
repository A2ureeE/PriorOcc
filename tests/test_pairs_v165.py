from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tools.eval import pair_targets_v165 as targets, protocol_v165 as motion
from tools.eval import bench_priorocc_window as bench


def box(x, status='moving'):
    return dict(class_id=4, status=status, translation=[x, .2, 0.],
                rotation=[1., 0., 0., 0.], size=[.5, .5, .5])


def synthetic(status='moving', duplicate=False):
    old = np.full((106, 103, 4), 17, np.uint8)
    new = old.copy()
    old[100, 100, 2] = 4
    new[103, 100, 2] = 4
    s = targets.audit.Strata.__new__(targets.audit.Strata)
    s.labels = {0:torch.from_numpy(old), 1:torch.from_numpy(new)}
    s.masks = {i:torch.ones_like(gt,dtype=torch.bool) for i,gt in s.labels.items()}
    s.pose = {0:np.eye(4),1:np.eye(4)}
    s.box = {0:{'a':box(.2,status)},1:{'a':box(1.4,status)}}
    if duplicate:
        s.box[1]['b'] = box(1.4,status)
    s.cache = {}
    return s


def test_gold_world_and_visibility_filters():
    s = synthetic()
    group, = targets.groups(s,0,1)
    assert group.track == 'a' and group.cls == 4
    assert np.unravel_index(group.entered.item(),s.labels[1].shape) == (103,100,2)
    assert np.unravel_index(group.vacated.item(),s.labels[1].shape) == (100,100,2)
    for slot,coord in [(0,100),(1,100),(1,103)]:
        broken = synthetic()
        broken.masks[slot][coord,100,2] = False
        assert not targets.groups(broken,0,1)
    hidden = synthetic()
    hidden.labels[1][100,100,2] = 5
    assert not targets.groups(hidden,0,1)
    assert not targets.groups(synthetic(duplicate=True),0,1)
    assert not targets.groups(synthetic('parked'),0,1)


def test_windows_reject_evaluation_and_foreign_indices():
    with pytest.raises(ValueError):
        targets.training_rows(SimpleNamespace(split='test'),{},[])
    with pytest.raises(ValueError):
        targets.training_rows(SimpleNamespace(split='train',ids=[2],rows={2:{}}),{},[0,1,2,3,4,5])


def group(track,positive,negative,c=4):
    return targets.Group(track,c,np.array(positive),np.array(negative))


def bank(reverse=False):
    fleet = [group('a',[0,1],[2]),group('b',[3],[4,5]),group('c',[6],[7])]
    if reverse:
        fleet.reverse()
    people = [group('d',[1],[6],7)]
    return targets.Bank({'first':{1:fleet,2:people}, 'second':{1:[group('e',[1],[2])]}})


def plan(arm='paired',reverse=False,keys=('first','second')):
    return bank(reverse).plan(keys,arm)


def test_identical_queries_marginals_and_control_is_not_identity():
    a,b = plan(),plan('unpaired')
    assert len(a.sites)==12
    assert len(a.edges)==8
    for key in ('sites','lengths','weights'):
        torch.testing.assert_close(getattr(a,key),getattr(b,key),rtol=0,atol=0)
    assert (a.edges[:,0]==a.edges[:,1]).all()
    assert (b.edges[:,0]!=b.edges[:,1]).sum()==6
    for axis in (0,1):
        w = [torch.zeros(5).scatter_add_(0,v.edges[:,axis],v.weights) for v in (a,b)]
        torch.testing.assert_close(w[0],w[1])
        assert w[0].sum().item()==pytest.approx(2/85)
    with pytest.raises(ValueError):
        plan('bad')
    with pytest.raises(ValueError):
        plan(keys=('first','first'))
    with pytest.raises(ValueError):
        plan(keys=('wrong',))


def test_gold_conditional_exchange_and_permutation():
    a,b = plan(),plan('unpaired')
    scores = torch.tensor([3.,5.,1., 1.,-3.,1., -1.,1., 4.,1., 8.,4.],requires_grad=True)
    expected = (F.softplus(torch.tensor([-3.,-2.,2.,-3.])).mean()+F.softplus(torch.tensor(-4.)))/85
    torch.testing.assert_close(motion.exchange(scores,a),expected)
    assert not torch.isclose(motion.exchange(scores,b),expected)
    torch.testing.assert_close(motion.exchange(scores+50,b),motion.exchange(scores,b))
    g = torch.autograd.grad(motion.exchange(scores,a),scores)[0]
    assert g[0]<0 and g[2]>0 and abs(float(g.sum()))<1.e-8
    torch.testing.assert_close(plan('unpaired',True).sites,b.sites)


def test_sparse_vote_values_and_gradients_match_original():
    torch.manual_seed(165)
    y = torch.randn(2,3,2,2,18,requires_grad=True)
    prev = torch.randn_like(y)
    maps = torch.randint(-1,6,(2,5,3,6))
    ids = torch.randint(0,12,(2,5,8))
    sites = torch.tensor([[i,k,int(j)] for k in range(5) for i in range(2) for j in ids[i,k]])
    obs = motion.sparse_votes(y,prev,maps,sites)
    ref = bench.selected_votes(y,prev,maps,ids).reshape(-1,4,18)
    torch.testing.assert_close(obs,ref)
    coeff = torch.randn_like(obs)
    torch.testing.assert_close(torch.autograd.grad((obs*coeff).sum(),y)[0],
                               torch.autograd.grad((ref*coeff).sum(),y)[0])


def test_nonzero_spatial_and_path_signal_without_direct_bias_or_history_gradient():
    torch.manual_seed(17)
    y = torch.randn(2,2,2,2,18,requires_grad=True)
    prev = torch.randn_like(y,requires_grad=True)
    maps = torch.randint(-1,4,(2,5,3,4))
    head = bench.fp.PathHead('flux')
    head.occupancy = bench.fp.PathHead('dual')
    a = motion.loss(head,y,prev,maps,plan())
    a.backward()
    for obj in (y,head.routes,head.occupancy.routes,head.agreement,head.direction):
        assert obj.grad.isfinite().all() and obj.grad.norm()>0
    assert prev.grad is None and head.bias.grad is None and head.occupancy.bias.grad is None
    with torch.no_grad():
        head.bias.add_(torch.randn(18)*80)
        head.occupancy.bias.add_(torch.randn(18)*80)
    torch.testing.assert_close(motion.loss(head,y,prev,maps,plan()),a,rtol=0,atol=0)


def test_batch_without_pairs_has_connected_zero():
    data = targets.Bank({'a':{},'b':{3:[group('one',[1],[0])]}})
    empty = data.plan(['a'],'paired')
    y = torch.randn(1,1,1,2,18,requires_grad=True)
    v = motion.loss(None,y,None,None,empty)
    assert v.item()==0.
    v.backward()
    assert torch.equal(y.grad,torch.zeros_like(y))
