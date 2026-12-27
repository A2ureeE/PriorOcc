import numpy as np
import pytest

from tools.eval import proposal_v182 as p
from tools.eval import shape_v174 as shape
from tools.eval import reflect_v174 as reference


def frame(x):
    feat = dict(xy=np.array([[x,100],[x,101]]),label=np.array([[4,17],[4,17]]),
                scores=np.ones((2,2,2)),camera=np.ones((2,4)))
    part = shape.components(feat,4)
    peak = np.zeros((200,200),np.float16)
    peak[x,100:102] = 1.
    return part,peak


def test_causal_proposal_reproduces_short_and_stays_put_without_evidence():
    current = frame(100)
    prior = frame(97)
    expected = reference.velocity(current[0],prior[0],current[1],prior[1],np.eye(3),.5)
    a = p.propose(current,prior,np.eye(3),.5)
    assert np.array_equal(a.velocity[a.group],expected)
    assert a.permit.tolist()==[True]
    assert np.allclose(a.velocity,[[2.4,0.]])
    assert a.safe.tolist()==[True]
    assert a.features.shape==(1,len(p.FIELDS))
    assert np.isfinite(a.features).all()
    for prev,dt in ((None,.5),(prior,0.),(prior,1.),(current,.5),((prior[0],current[1]),.5)):
        bad = p.propose(current,prev,np.eye(3),dt)
        assert not bad.permit.any() and not bad.safe.any()
        assert not bad.velocity.any()


def test_batch_offsets_and_fallback_do_not_route_between_samples():
    current = frame(100)
    prior = frame(97)
    a = p.propose(current,prior,np.eye(3),.5)
    b = p.propose(current,None,np.eye(3),.5)
    out = p.bundle([a,b],'short')
    assert out.xy.shape==(4,3)
    assert np.array_equal(out.xy[:,0],[0,0,1,1])
    assert np.array_equal(out.group,[0,0,1,1])
    assert np.array_equal(out.weight,[[1,1],[0,0]])
    assert np.array_equal(out.velocity,a.velocity.tolist()+b.velocity.tolist())


def test_geometric_guard_keeps_car_stationary_when_motion_within_one_cell():
    a = p.propose(frame(100),frame(99),np.eye(3),.5)
    assert a.permit.any()
    assert not a.safe.any()
    assert not p.bundle([a],'geometry').weight.any()


def test_ego_translation_alone_does_not_generate_forecast_motion():
    pose = np.eye(3)
    pose[0,2] = 1.2
    a = p.propose(frame(100),frame(97),pose,.5)
    assert not a.safe.any()
    assert np.allclose(a.velocity,0.,atol=1.e-10)
    assert not np.rint(a.velocity/.4).any()


def test_empty_current_frame_keeps_batch_and_index_layout():
    shape0 = shape.components(dict(xy=np.empty((0,2)),label=np.empty((0,16))),4)
    no_sources = (shape0,np.zeros((200,200),np.float16))
    history = frame(97)
    part = p.propose(no_sources,history,np.eye(3),.5)
    bundle = p.bundle([part,part],'short')
    assert bundle.xy.shape==(0,3)
    assert bundle.features.shape==(0,len(p.FIELDS))
    assert bundle.velocity.shape==bundle.weight.shape==(0,2)
    assert not p.propose(history,no_sources,np.eye(3),.5).permit.any()


def test_fitted_head_cannot_override_missing_visual_evidence():
    x = np.zeros((4,len(p.FIELDS)))
    x[:,0] = [-3,-2,2,3]
    score = p.fit(x,np.array([-2.,-1.,1.,2.]),np.zeros(4,bool),False)
    assert score.predict(x).tolist()==[False,False,True,True]
    guard = p.fit(x,np.array([-2.,-1.,1.,2.]),np.ones(4,bool),True)
    assert not guard.predict(x).any()
    no_evidence = p.fit(x,np.zeros(4),np.zeros(4,bool),False)
    assert not no_evidence.predict(x).any()
    prior = p.propose(frame(100),None,np.eye(3),.5)
    positive = p.fit(x,np.ones(4),np.zeros(4,bool),False)
    assert not p.bundle([prior],'value',[positive,positive]).weight.any()
    restored = p.Linear.from_data(score.data())
    assert np.array_equal(score.predict(x),restored.predict(x))
    with pytest.raises(ValueError):
        p.fit(x[:3],np.ones(4),np.ones(4,bool),False)
