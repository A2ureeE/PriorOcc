"""Independent sparse forecast re-scoring and complement identities."""
import numpy as np
import pytest

from tools.eval import analyze_v217 as audit, stream_v175 as stream


def test_code_replays_fixed_seventeen_counts_with_empty_unions():
    rng = np.random.default_rng(217)
    x = rng.integers(0,200,size=(3,5,18,18),dtype=np.int32)
    x[1,:,:,7] = 0
    x[1,:,7,:] = 0
    mp = audit.metrics(x)
    for i in range(3):
        for k in range(5):
            ref = stream.protocol['scores'](x[i,k])
            for j,key in enumerate(audit.METRICS):
                if key in ref:
                    assert mp[i,k,j] == pytest.approx(ref[key])
    assert not mp[1,:,3].any()


def test_two_orders_exactly_recover_native_minus_no_lower_context():
    scores = dict(native=np.array([4.,2.]),drop=np.array([1.,3.]),
                  gap=np.array([3.,5.]),covered=np.array([2.,1.]))
    x,y,joint = audit.effects(scores,'gap','covered')
    np.testing.assert_allclose(x+y,scores['native']-scores['drop'])
    u,v,z = audit.effects(scores,'covered','gap')
    np.testing.assert_allclose(np.stack([x,y,joint]),np.stack([v,u,z]))
    assert joint.tolist() == [0.,-1.]


def test_a_hidden_target_must_be_in_the_original_forecast_denominator():
    cm = np.ones((2,5,18,18),np.int32)
    hidden = cm[:,1:].copy()
    np.testing.assert_array_equal(audit.series(cm,hidden)['hidden'],audit.series(cm,hidden)['future'])
    hidden[1,1,4,4] += 1
    with pytest.raises(ValueError,match='visibility'):
        audit.series(cm,hidden)
