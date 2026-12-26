import numpy as np
import torch

from tools.eval.audit_column_sources import evidence,pairs


def test_pairs_require_distinct_extremes_and_visible_occupied_support():
    y = np.array([[[11,7,11,17],[255,17,4,7],[11,7,17,8]]],dtype=np.uint8)
    visible = np.ones_like(y,dtype=bool)
    visible[0,2,3] = False
    rows,stats = pairs(y,visible)
    np.testing.assert_array_equal(rows,[[0,1,2,3,4,7],[0,2,0,1,11,7]])
    assert stats[-1]==(3,3,2) and stats[7]==(3,3,2) and stats[8]==(0,0,0)
    empty,stats = pairs(y,~np.ones_like(visible))
    assert empty.shape==(0,6) and stats[-1]==(0,0,0)


def test_column_score_uses_yx_order_and_has_ties_for_unsupported_or_independent():
    z = torch.zeros(51,3,2)
    z[11,2,1],z[17+7,2,1],z[34+11,2,1] = .8,.3,.6
    z[34+7,2,1] = .2
    z[7,1,0] = z[11,1,0] = z[17+7,1,0] = z[17+11,1,0] = .5
    p = torch.tensor([[1,2,0,1,11,7],[0,1,1,3,11,7],[1,0,2,4,11,7]])
    flags = evidence(z,p)
    assert flags[0].tolist()==[True,True,False,True,True,False,True,False]
    assert flags[1].tolist()==[True,False,False,False,False,False,False,False]
    assert not flags[2].any()
    p[0,4:] = torch.tensor([7,11])
    assert evidence(z,p)[0,2] and evidence(z,p)[0,5]
