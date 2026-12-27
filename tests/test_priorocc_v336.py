import numpy as np
import pytest

from projects.priorocc31 import stream
from tools.eval import trajectory_v329 as reference


def test_online_forecast_matches_both_measured_intervals():
    rng = np.random.default_rng(336)
    for _ in range(80):
        delta = np.stack([np.eye(4)]*2)
        for step in delta:
            step[:2,[0,1,3]] = stream.ego.integrate(rng.normal(size=3)*[3.,.08,.12])[:2]
        gaps = rng.uniform(.38,.62,size=2)
        online = stream.path(delta,gaps,None)
        expected = reference.limited(delta,gaps)
        np.testing.assert_array_equal(online.delta,delta[-1])
        np.testing.assert_allclose(online.forecast,expected,atol=1.e-12,rtol=0.)


def test_warmup_does_not_invent_missing_history():
    delta = np.stack([np.eye(4)]*2)
    pose = delta[1]
    for gaps in ([0.,0.],[0.,.52]):
        assert stream.path(delta,gaps,pose) is pose
    with pytest.raises(ValueError):
        stream.path(delta,[.5,0.],pose)
