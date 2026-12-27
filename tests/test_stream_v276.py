import pytest
import torch
from tools.eval import stream_v276 as stream


class Identity:
    def __init__(self):
        self.calls = []
    def encode(self,x):
        self.calls.append(x)
        return x
    def decode(self,x,raw,clock):
        assert list(x)==list(raw) and clock=='public'
        return torch.tensor(x)


def test_current_image_once_and_never_cross_recordings():
    scenes = ['a']*4+['b']*3
    fake = Identity()
    ring = stream.Ring(fake,scenes,range(7),range(7))
    with pytest.raises(ValueError):
        ring.predict(1)
    rows = []
    for j in range(len(scenes)):
        rows.append(ring.predict(j).tolist())
        assert len(ring.cache)<=2
        assert all(scenes[k]==scenes[j] for k in ring.cache)
    assert rows==[[0,0,0],[1,0,0],[2,1,0],[3,2,1],[4,4,4],[5,4,5],[6,5,4]]
    assert fake.calls==list(range(7))


def test_repeated_input_has_no_past_views():
    scenes = ['a']*3
    ring = stream.Ring(Identity(),scenes,list(range(3)),list(range(3)),repeat=True)
    assert [ring.predict(j).tolist() for j in range(3)]==[[i]*3 for i in range(3)]
