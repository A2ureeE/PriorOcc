from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import diagnose_v202 as diag


def test_removing_car_probability_preserves_mass_and_other_classes():
    x = torch.tensor([[.1,0.,0.,0.,.6]+[0.]*12+[.3]])
    y = diag.release(x)
    assert torch.allclose(y.sum(1),x.sum(1))
    assert y[0,4]==0 and y[0,0]==x[0,0] and torch.isclose(y[0,17],torch.tensor(.9))
    assert x[0,4]>.5


def test_route_counterfactuals_separate_history_local_and_noncar():
    # With equal path weights, three pure car channels and one pure free
    # channel tie after removal of one path. Ties favour class 4.
    head = diag.m.fp.PathHead('flux')
    head.occupancy = diag.m.fp.PathHead('dual')
    car = torch.zeros(5,18)
    car[:,4] = 1.
    air = diag.release(car)
    other = torch.zeros(5,18)
    other[:,11] = 1.
    abcd = [car.clone() for _ in range(4)]
    abcd[2][0] = air[0]
    abcd[3][0] = air[0]
    abcd[0][1] = air[1]
    abcd[1][1] = air[1]
    abcd[3][2] = air[2]
    for x in abcd:
        x[4] = other[4]
    with torch.no_grad():
        flags,causes = diag.interventions(head,1,abcd)
    assert np.array_equal(np.stack(causes).sum(0),np.ones(5))
    assert np.array_equal(np.stack(causes).argmax(0),[0,2,3,2,5])
    assert not flags[11][4]


def test_motion_partition_distinguishes_height_mismatch_and_capacity():
    obs = SimpleNamespace(proposal=SimpleNamespace(permit=np.array([True,False])))
    plan = SimpleNamespace(group=torch.tensor([0,1]))
    lookup = torch.tensor([0,1,-1])
    patch = (lookup,None,None)
    amount = torch.zeros((2,16))
    arrival = amount.clone()
    amount[0,1:4] = torch.tensor([.2,.2,1.])
    arrival[0,2] = .1
    a = torch.tensor([-1,0,0,0,1,0,0,0,0])
    z = torch.tensor([0,0,0,0,0,0,1,2,3])
    prior = torch.zeros(len(a),18)
    prior[:,4] = 1.
    prior[3,4] = 0.
    same_site = np.arange(len(a))>=3
    same_col = np.arange(len(a))>=2
    _,stages = diag.departure(obs,plan,patch,amount,arrival,lookup,a,z,prior,same_site,same_col)
    assert np.array_equal(np.stack(stages).argmax(0),[0,1,2,3,4,5,7,6,8])
