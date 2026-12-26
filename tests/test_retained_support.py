"""Synthetic CPU checks of equal-cost RGB selection and exact support ceilings."""
from itertools import combinations

import numpy as np
import pytest
import torch

from tools.eval import audit_retained_support as audit


def covered(m):
    return torch.nn.functional.max_pool1d(m[:, None].float(), 3, 1, 1).squeeze(1)


@pytest.mark.parametrize('bins', [5, 6, 7, 8, 9, 10])
def test_cover_is_optimal_at_fixed_budget(bins):
    torch.manual_seed(bins)
    k = torch.arange(1, bins+1)
    dp = torch.rand(bins,bins).softmax(1)
    chosen = audit.cover(dp, k)
    assert torch.equal(chosen.sum(1), k)
    for prob, size, selected in zip(dp, k.tolist(), covered(chosen)):
        candidates = torch.tensor(list(combinations(range(bins), size)))
        masks = torch.zeros(len(candidates), bins).scatter_(1, candidates, 1.)
        torch.testing.assert_close(prob @ selected, (covered(masks) @ prob).max())


def test_selection_preserves_k_and_joint_budget():
    dp = torch.tensor([[.4,.3,.2,.1], [.25,.25,.25,.25]])
    conf = torch.tensor([[.2,.9,.8,.7], [.1,.1,.1,.9]])
    live, joint, expanded = audit.selection(dp,conf)
    assert live.tolist() == [[True,True,False,False], [True,False,False,False]]
    assert joint.tolist() == [[False,True,True,False], [False,False,False,True]]
    assert torch.equal(expanded.sum(1), live.sum(1))


def test_oracle_pays_once_per_shared_depth_and_uses_only_eligible_hits():
    ray = np.array([0,0,0,0,1,1,1])
    depth = np.array([0,0,1,3,2,3,4])
    budget = np.array([1,2])
    assert audit.score_oracle(ray,depth,budget,np.ones(7,bool),5) == 4
    assert audit.score_oracle(ray,depth,budget,np.array([0,1,1,1,1,0,0],bool),5) == 2
    assert audit.score_oracle(ray,depth,budget,np.zeros(7,bool),5) == 0


def test_depth_and_class_must_match_in_the_same_bin():
    masks = np.array([[[0,1,0,0], [0,0,0,1]]], dtype=bool)
    top = np.array([[4,7,7,4], [7,4,4,7]])
    scores, _ = audit.support((masks, top), np.array([0,0,0,1,1]),
                              np.array([0,0,1,0,3]), np.array([4,7,7,7,4]))
    assert scores[0].astype(int).tolist() == [[0,1,0,0], [0,1,0,1], [1,1,1,1],
                                             [0,0,0,0], [1,1,0,0]]


@pytest.mark.parametrize('variant', [v for models in audit.GROUPS.values() for v in models])
def test_rgb_prediction_matches_live_joint_query(variant):
    b = audit.b
    torch.manual_seed(33)
    net = b.RealV7BenchModel(variant, torch.randn(152,256,1,1)*.01, torch.zeros(152)).eval()
    feat = torch.randn(2,256,2,3)
    inputs = feat
    raw = net.depth_conv(feat)
    dp, anchor, alpha, u, v = net.lifter.forward_marginal(raw[:,:88], raw[:,88:])
    if variant == 'Real_v101_assign':
        inputs = (feat,torch.randn(2,256,4,6),torch.randn(2,512,2,3))
        torch.nn.init.normal_(net.subcell.depth.weight, std=.1)
        logits, ownership = net.subcell(*inputs[1:])
        anchor = b.pv7.prior_anchor(anchor, logits.softmax(2).mean(1), learned=True)
        du, dv = b.subcell.factors(logits, ownership)
        u, v = torch.cat((u,du),1), torch.cat((v,dv),1)
    masks, top = audit.predict(net, inputs)
    r, d = torch.arange(12*88)//88, torch.arange(12*88)%88
    true = net.lifter.compute_live_joint_q(anchor,None,alpha,u,v,r//6,d,r,r%6,88,6).argmax(1)
    np.testing.assert_array_equal(top, true.reshape(12,88).numpy())
    threshold = dp > 1./88
    threshold.scatter_(1, dp.argmax(1,keepdim=True), True)
    np.testing.assert_array_equal(masks[0],threshold.permute(0,2,3,1).reshape(12,88).numpy())
