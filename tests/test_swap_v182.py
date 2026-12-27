from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import swap_v182 as s


def test_assignment_requires_similar_mass_extent_changed_cells_and_eligible_receiver():
    n = 8
    size = np.array([1.,1.9,8.,9.,100.,100.,1.2,1.e4])
    count = np.array([4,5,1,10,3,3,4,1])
    step = np.column_stack([np.arange(n),np.zeros(n)])
    step[5] = step[4]
    eligible = np.ones(n,bool)
    eligible[6] = False
    idx = s.assignment(size,count,step,eligible,np.random.default_rng(32))
    assert idx.tolist()==[1,0,2,3,4,5,6,7]


def test_assignment_is_reproducible_random_and_preserves_all_vectors():
    ids = np.arange(10)
    motion = np.column_stack([ids,ids])
    def sample(seed):
        return s.assignment(np.ones(10),np.ones(10),motion,np.ones(10,bool),np.random.default_rng(seed))
    first = sample(0)
    assert np.array_equal(first,sample(0))
    assert not np.array_equal(first,sample(1))
    assert np.array_equal(np.sort(first),ids)
    assert np.all(first!=ids)


def test_intervention_balances_mass_and_never_reads_identity_to_choose_donors():
    now = torch.zeros(15,5,1,18)
    now[...,17] = 1.
    now[[5,9],2,0,4] = .9
    now[[5,9],2,0,17] = .1
    # Reverse/other at one destination has limited free room.
    now[4,2,0,11],now[4,2,0,17] = .8,.2
    x = np.zeros((2,len(s.ev.prop.FIELDS)))
    x[:,0] = np.log1p(1.)
    p = s.ev.prop.Proposal(np.array([[5,2],[9,2]]),np.arange(2),
        np.array([[.8,0.],[-.8,0.]]),np.ones(2,bool),np.ones(2,bool),x)
    obs = SimpleNamespace(proposal=p,now=now)
    packet = s.transfer.plan(now,p,1)
    patches,m = s.intervention(obs,packet,p.permit,np.random.default_rng(8))
    assert m.ids.tolist()==[1,0]
    assert np.allclose(m.mass,[.2,.9])
    assert np.isclose(patches['own'][2]['debit'],patches['other'][2]['debit'])
    assert tuple(s.reliability(m,np.array(['a','a']))[6:9])==(0,2,0)
    assert tuple(s.reliability(m,np.array(['a','b']))[6:9])==(2,0,0)
    assert tuple(s.reliability(m,np.array(['a','']))[6:9])==(0,0,2)
    _,empty = s.intervention(obs,packet,np.array([True,False]),np.random.default_rng(8))
    assert empty.ids.tolist()==[0,1] and empty.mass.sum()==0.
