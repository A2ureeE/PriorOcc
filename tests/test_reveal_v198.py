import numpy as np
import pytest
import torch

from tools.eval import reveal_v198 as reveal
from tools.eval import record_v198 as record


def batch(n):
    short = np.full((n,16),17,np.uint8)
    still = short.copy()
    still[:,3] = 4
    debit = np.zeros_like(short,dtype=float)
    debit[:,3] = .5
    arrival = np.zeros_like(debit)
    old = short.copy()
    old[:,0] = 11
    latent = np.zeros((n,16,4))
    latent[:,0,0] = .6
    votes = np.zeros_like(latent,dtype=np.uint8)
    votes[:,0,0] = 9
    return still,short,debit,arrival,old,latent,votes


def test_no_reveal_without_real_change_or_with_incoming_or_retained_car():
    a,b,d,r,old,p,v = batch(6)
    a[1,3] = 17
    d[2,3] = 0.
    r[3,3] = .01
    r[4,5] = .1
    b[5,10] = 4
    gate,out = reveal.readout(a,b,d,r,old,p,v)
    assert gate.eligible.tolist()==[True,False,False,False,False,False]
    assert np.array_equal(out['consensus'][:,0],[11,17,17,17,17,17])
    assert all(np.array_equal(x[1:],b[1:]) for x in out.values())


def test_absent_history_or_car_obstructs_only_the_historical_readout():
    a,b,d,r,old,p,v = batch(4)
    old[0] = 255
    old[1,9] = 4
    old[2,0] = 12
    v[3,0,0] = 8
    _,out = reveal.readout(a,b,d,r,old,p,v)
    assert np.array_equal(out['consensus'],b)
    assert np.array_equal(out['history'][:,0],[17,17,12,11])
    assert np.array_equal(out['perimeter'][:,0],[11,11,11,17])


def test_only_one_height_below_release_and_only_available_spaces():
    a,b,d,r,old,p,v = batch(4)
    v[:,1,2] = 9
    old[:,1] = 13
    p[:,1,2] = .8
    v[:,4,0] = 16
    old[:,4] = 11
    p[:,4,0] = .9
    b[1,0] = 7
    b[2,0] = 12
    b[3,10] = 14
    _,out = reveal.readout(a,b,d,r,old,p,v)
    assert np.array_equal(out['consensus'][:,0],[11,7,12,17])
    assert np.array_equal(out['consensus'][:,1],[17,13,17,17])
    assert np.array_equal(out['history'][:,1],[13,13,17,17])
    assert np.array_equal(out['reclass'][:,0],[17,7,11,17])
    assert np.array_equal(out['layer'][:,0],[11,7,12,11])
    for x in out.values():
        assert ((x!=b).sum(1)<=1).all() and np.array_equal(x[:,4:],b[:,4:])


def test_empty_actions_and_invalid_votes_are_handled():
    gate,out = reveal.readout(*batch(0))
    assert not gate.eligible.any() and out['consensus'].shape==(0,16)
    x = batch(1)
    x[-1][:,0,1] = 9
    with pytest.raises(ValueError):
        reveal.readout(*x)
    x = batch(1)
    x[2][0,0] = np.nan
    with pytest.raises(ValueError):
        reveal.readout(*x)


def test_ledger_distinguishes_received_and_sent_mass_at_same_voxel():
    x = torch.zeros(200,200,16,18)
    x[...,17] = 1.
    xy = torch.tensor([[10,10],[10,11]])
    x[10,10:12,1,4] = .6
    x[10,10:12,1,17] = .4
    velocity = np.array([[0.,.8],[0.,.8]])
    patches,*_ = record.prior.full.stage(x,xy,velocity,1)
    for key in ('forward',):
        patch = patches[key]
        d,r = record.ledger(x,xy,velocity,patch,1)
        q = patch[0][2011]
        assert d[q,1]>0 and r[q,1]>0 and torch.isclose(d[q,1],r[q,1])
        assert not d[:,2:].any() and not r[:,2:].any()


def test_perimeter_excludes_center_and_invalid_border_neighbours():
    x = torch.zeros(200,200,16,18,dtype=torch.float16)
    x[...,11] = 1.
    x[10,10,:,12] = 2.
    votes = record.perimeter(x,torch.tensor([2010,0]))
    assert (votes[0,:,0]==16).all() and (votes[1,:,0]==5).all()
    assert not votes[:,:,1:].any()
