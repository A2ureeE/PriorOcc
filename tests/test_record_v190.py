import numpy as np

from tools.eval import record_v190 as r


def test_perimeter_uses_only_current_predicted_surfaces():
    y = np.full(r.truth.GRID,17,dtype=np.uint8)
    y[:,:,2] = 11
    y[100,100,2] = 4
    y[100,100,3] = 4
    y[105,107,4] = 13
    actual = r.surface_map(y).reshape(200,200,-1)
    assert actual[100,100].tolist()==[-1,-1,11,2,1]
    assert actual[105,107].tolist()==[13,4,11,2,0]
    assert actual[0,0].tolist()==[11,2,11,2,0]


def test_predicted_surface_history_abstains_instead_of_filling_without_support():
    y = np.full(r.truth.GRID,17,dtype=np.uint8)
    y[2,2,10] = 14
    actual = r.surface_map(y).reshape(200,200,-1)
    assert actual[2,2].tolist()==[14,10,-1,-1,0]
    assert actual[2,3].tolist()==[-1,-1,-1,-1,0]
    assert actual[2,4].tolist()==[-1,-1,14,10,0]
