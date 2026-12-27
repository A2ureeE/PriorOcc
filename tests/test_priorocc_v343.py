import numpy as np
import pytest
from tools.eval import fold_v343 as fold


def test_windows_stay_inside_one_log():
    ids = np.repeat(np.arange(4),10)
    scenes = np.repeat(['w','x','y','z'],10)
    train,hold = fold.indices(ids,0,scenes,[2,12,22,32])
    assert len(train)==30 and hold==list(range(10))
    with pytest.raises(ValueError):
        fold.indices(ids,1,scenes,[19])
    with pytest.raises(ValueError):
        fold.indices(ids,3,np.repeat(['w','x','y','w'],10),[12])
