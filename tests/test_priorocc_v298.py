"""Training-only visibility and exposure accounting."""
from types import SimpleNamespace
import numpy as np
import torch
from tools.eval import fit_v298 as target


def test_swaps_and_invisible_are_distinct():
    past = np.array([17,4,4,2,255,11])
    future = np.array([4,17,4,4,4,12])
    v = target.events(past,future)
    np.testing.assert_array_equal(v.sum(1),np.ones(6))
    np.testing.assert_allclose(v,[[1,0,0,0],[0,1,0,0],[0,0,1,0],[.5,.5,0,0],[0,0,0,1],[0,0,0,1]])


def test_group_normalization_and_empty_events():
    batches = [SimpleNamespace(label=torch.tensor([17,4])),SimpleNamespace(label=torch.tensor([7,7,7,7,7]))]
    group = torch.eye(4)[[0,1,2,3,3,3,3]]
    w = torch.cat(target.balance(group,batches))
    torch.testing.assert_close(w.mean(),torch.tensor(1.))
    torch.testing.assert_close(group.T@w,torch.full((4,),1.75))
    group[:,2] = 0.
    group[2,3] = 1.
    weight = torch.cat(target.balance(group,batches))
    assert torch.isfinite(weight).all() and weight.min()>0
    torch.testing.assert_close(weight.mean(),torch.tensor(1.))
