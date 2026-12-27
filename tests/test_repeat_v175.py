import pytest
import torch
from tools.eval.repeat_v175 import exact


def test_roundtrip_requires_tensor_type_contents_and_non_tensor_state():
    state = {'schedule':(3,[.01]),'rng':[1.,torch.arange(8)],'opt':{'moment':torch.ones(12)}}
    assert exact(state,state)==20
    for diff in (dict(rng=[1.,torch.zeros(8,dtype=torch.long)]),
                 dict(schedule=(4,[.01])),dict(schedule=[3,[.01]]),
                 dict(opt={'moment':torch.ones(12).half()}),dict(opt={}),dict(spare=None)):
        with pytest.raises(ValueError):
            exact(state,{**state,**diff})
