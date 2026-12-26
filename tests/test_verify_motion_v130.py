import numpy as np
import pytest
import torch

from tools.eval import verify_motion_v130 as verify


def test_protocol_permits_only_recorded_source_hash_differences():
    a = dict(fold='C', seed=0, train=[1,3], hashes={'data.pt':'data', 'model.py':'abc'})
    b = dict(a, hashes={'data.pt':'data', 'model.py':'def'})
    assert verify.changes(a,b) == {'model.py': ['abc','def']}
    with pytest.raises(ValueError):
        verify.changes(a, dict(a, train=[2,3]))
    with pytest.raises(ValueError):
        verify.changes(a, dict(a, hashes={'data.pt':'new', 'model.py':'abc'}))


def test_exact_replay_checks_float_and_integral_buffers():
    a = {'w':torch.tensor([1.]), 'counter':torch.tensor(1)}
    assert verify.state_differences(a,a) == {}
    b = dict(a, counter=torch.tensor(2))
    assert verify.state_differences(a,b) == {'counter':1.}
    with pytest.raises(ValueError):
        verify.state_differences(a, {'w':torch.tensor([1.])})
    with pytest.raises(ValueError):
        verify.state_differences(a, dict(a, w=torch.tensor([1.],dtype=torch.float64)))


def test_array_replay_requires_identical_shape_dtype_and_values(tmp_path):
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    np.savez(a, x=np.array([0,1], dtype=np.int32))
    np.savez_compressed(b, x=np.array([0,1], dtype=np.int32))
    assert verify.same_arrays(a, b)
    np.savez_compressed(b, x=np.array([0,1], dtype=np.float32))
    assert not verify.same_arrays(a, b)
    np.savez_compressed(b, x=np.array([0,2], dtype=np.int32))
    assert not verify.same_arrays(a, b)
    np.savez_compressed(b, y=np.array([0,1], dtype=np.int32))
    assert not verify.same_arrays(a, b)
