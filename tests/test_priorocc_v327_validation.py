import numpy as np
import pytest
from tools.eval.validate_v327 import Delayed


def test_score_on_target_arrival_and_reset_every_scene():
    recorder = Delayed(14,[2,9],['a']*7+['b']*7)
    visible = np.ones((1,1,1),bool)
    for j in range(14):
        # Every future step predicts its corresponding future class perfectly.
        predicted = (np.arange(5,dtype='u1')+j).reshape(5,1,1,1)
        recorder.score(j,predicted,np.full(visible.shape,j,dtype='u1'),visible)
    counts = recorder.finish()
    assert counts.sum()==22
    for j in [2,9]:
        np.testing.assert_array_equal(counts[j].trace(axis1=1,axis2=2),np.ones(5))
        assert counts[j,4,j+4,j+4]==1
    assert counts[6,1].sum()==0 and counts[7,0].sum()==1
    with pytest.raises(ValueError):
        recorder.score(10,predicted,np.zeros_like(visible,dtype='u1'),visible)


def test_incomplete_scene_cannot_be_scored_as_an_anchor():
    recorder = Delayed(7,[2],['a']*4+['b']*3)
    visible = np.ones((1,1,1),bool)
    for j in range(7):
        recorder.score(j,np.zeros((5,1,1,1),dtype='u1'),np.ones_like(visible,dtype='u1'),visible)
    with pytest.raises(AssertionError):
        recorder.finish()
