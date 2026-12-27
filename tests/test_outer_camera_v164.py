from types import SimpleNamespace

import pytest

from tools.eval import outer_camera_v164 as v


def test_metadata_matches_six_transforms_per_camera_and_only_fitting_tokens():
    data = SimpleNamespace(ids=[2,3,7], rows={i:dict(token=str(i)) for i in [2,3,7]})
    stats = v.exposure(data, {'2':6,'3':6,'7':6}, 'reflect', 1)
    assert stats == dict(views=108,flipped=54,visits=18)
    assert v.exposure(data, {'2':6,'3':6,'7':6}, 'longer', 0)['flipped']==0
    for visits in ({'2':6,'3':6,'7':5},{'2':6,'3':6,'7':6,'held':1}):
        with pytest.raises(ValueError):
            v.exposure(data,visits,'reflect',1)
    with pytest.raises(ValueError):
        v.exposure(data,{'2':6,'3':6,'7':6},'unknown',1)


def test_same_update_order_and_epoch_guard():
    ids = list(range(137))
    order = v.order_sha(ids,0)
    assert order == v.order_sha(ids,0)
    assert order != v.order_sha(ids,1)
    assert order != v.order_sha(ids[1:],0)
    with pytest.raises(ValueError):
        v.order_sha(ids+ids[:1],0)
