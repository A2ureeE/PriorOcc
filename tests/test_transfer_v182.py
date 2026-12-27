import numpy as np
import torch

from tools.eval import proposal_v182 as proposal
from tools.eval import transfer_v182 as move


def candidates():
    xy = np.array([[4,4],[5,4],[7,4]])
    return proposal.Proposal(xy,np.array([0,0,1]),np.array([[.8,0.],[-.8,0.]]),
        np.ones(2,bool),np.ones(2,bool),np.zeros((2,len(proposal.FIELDS))))


def grid():
    now = torch.zeros((11,9,2,18))
    now[...,17] = 1.
    for x in (4,5,7):
        now[x,4,0,17],now[x,4,0,4] = .3,.7
        now[x,4,1,17],now[x,4,1,7] = .2,.8
    return now


def head():
    h = move.tp.fp.PathHead('flux').eval()
    h.occupancy = move.tp.fp.PathHead('dual').eval()
    with torch.no_grad():
        for q in (h,h.occupancy):
            q.routes[1] = torch.tensor([30.,0.,0.,0.])
    return h


def test_isolated_updates_equal_one_at_a_time_transport():
    now,part = grid(),candidates()
    p = move.plan(now,part,1)
    groups,sites,delta = move.edits(p)
    assert set(groups)=={0,1}
    assert len(set(zip(groups,sites)))==len(groups)
    assert np.allclose(np.bincount(groups,weights=delta),0,atol=1e-6)
    # Source 7 shares the forward destination with source 5. Source 5
    # is further limited by the weaker reverse capacity at source 4.
    assert np.isclose(p.share[2,0],.5/.7)
    assert np.isclose(p.share[1,0],.3/.7)
    for g in (0,1):
        lookup,values,_ = move.patch(now,p,np.arange(2)==g,'forward')
        out = now.clone().reshape(-1,2,18)
        mask = lookup[:-1]>=0
        out[mask] = values[lookup[:-1][mask]]
        raw = now.clone().reshape(-1,18)
        q = groups==g
        raw[sites[q],4] += torch.as_tensor(delta[q])
        raw[sites[q],17] -= torch.as_tensor(delta[q])
        assert torch.allclose(out.reshape(-1,18),raw,atol=1.e-6)
        assert torch.equal(out[:,1,7],now.reshape(-1,2,18)[:,1,7])


def test_scored_isolated_groups_match_replaying_each_candidate_at_all_sites():
    now,part,h = grid(),candidates(),head()
    p = move.plan(now,part,1)
    t = torch.arange(99,dtype=torch.int32)[:,None].expand(-1,3).clone()
    t[5,0] = -1
    t[60,0] = t[49,0]
    valid = torch.arange(198)
    old = torch.zeros_like(now)
    with torch.no_grad():
        base = move.tp.predict((old,now),t,valid,h,1,{})[0].numpy()
        g,j,result = move.isolated(old,now,t,valid,h,p)
        for c in (0,1):
            exact = move.patch(now,p,np.arange(2)==c,'forward')
            truth = move.tp.predict((old,now),t,valid,h,1,{'x':exact})[-1].numpy()
            observed = base.copy()
            observed[j[g==c]] = result[g==c]
            assert np.array_equal(observed,truth)


def test_object_guards_detect_any_harm_not_pooled_cancellation():
    # Tracks 0 and 1 move, 2 and 3 remain static.
    old = np.array([4,17,17,4,4,17])
    groups = np.array([0,0,1,1])
    touched = np.array([0,2,4,5])
    labels = np.array([17,4,17,4])
    areas = [(np.array([0]),np.array([1])),(np.array([2]),np.array([3])),
             (np.array([4]),np.array([],int)),(np.array([5]),np.array([],int))]
    d = move.guards(old,groups,touched,labels,areas,2)
    assert d['joint_loss'].tolist()==[True,False]
    assert d['static_loss'].tolist()==[False,True]
    assert d['static_delta'].tolist()==[0,0]


def test_no_capacity_means_no_movement():
    now,part = grid(),candidates()
    now[...,4] = 1.
    now[...,7] = now[...,17] = 0.
    p = move.plan(now,part,1)
    assert not p.share.any()
    assert all(len(x)==0 for x in move.edits(p))


def test_masking_one_group_never_reassigns_the_freed_capacity():
    now,part = grid(),candidates()
    p = move.plan(now,part,1)
    weights = np.array([False,True])
    f = move.patch(now,p,weights,'forward')
    r = move.patch(now,p,weights,'reverse')
    assert np.isclose(f[2]['debit'],.5)
    assert np.isclose(r[2]['debit'],.5)
    assert np.isclose(f[1][f[0][6*9+4],0,4],.5)
    assert np.isclose(r[1][r[0][8*9+4],0,4],.5)
