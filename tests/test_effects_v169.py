import numpy as np
import pytest

from tools.eval import effects_v169 as e


def test_joint_change_decomposition_nonfree_vs_semantic_and_vacancy():
    # Same-class hit, nonfree, stale nonfree, stale same-class, joint.
    a = np.array([[.4,.6,.5,.1,.2],[.2,.7,.1,.1,.18]])
    b = np.array([[.25,.35,.2,.1,.2],[.2,.5,.2,.1,.16]])
    parts = e.decompose(a,b)
    assert np.allclose(parts.sum(1),a[:,4]-b[:,4])
    assert np.allclose(parts[:,2],0.)
    assert np.isclose(parts[0,0],.25*.65)
    assert np.isclose(parts[0,1],-.1*.65)
    assert np.isclose(parts[0,3],-.3*.325)
    with pytest.raises(ValueError):
        e.decompose(a,b+np.array([0.,0.,0.,0.,.1]))


def test_persistent_positions_require_an_entered_region_and_strict_subset():
    r = dict(entered=3,vacated=2,target=8,entered_natural_hit=2,entered_natural_occupied=2,
             target_natural_hit=4,target_natural_occupied=6,status='moving')
    assert e.eligible(r,'persistent')
    assert not e.eligible(dict(r,entered=0),'persistent')
    assert not e.eligible(dict(r,target=3),'persistent')
    assert not e.eligible(dict(r,alias=True),'paired_entered')
    assert not e.eligible(dict(r,alias=True),'other_entered')
    assert e.eligible(dict(r,vacated=0),'other_entered')
    assert np.allclose(e.rates(r,'persistent'),[.4,.8])


def test_rate_bounds_drop_one_use_physical_tracks():
    box = lambda name:dict(track=name,scene='A')
    rows = [box('x'),box('x'),box('y'),box('z')]
    d = np.array([0.,.2,.4,-.1])
    assert np.allclose(e.drop_one(rows,d),[3,2,1,0,.4/3,.1,0.,.25])
