from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tools.eval import outer_camera_v147 as outer


def test_three_disjoint_held_pairs_cover_each_frame_once():
    scenes = [s for pair in outer.FOLDS.values() for s in pair for _ in range(8)]
    scenes.append('unused')
    ids = list(range(48))
    seen = []
    for fold in outer.FOLDS:
        fit,held = outer.members(scenes,ids,fold)
        assert not set(fit)&set(held)
        assert {scenes[i] for i in held}==set(outer.FOLDS[fold])
        seen.extend(held)
    assert sorted(seen)==ids
    with pytest.raises(ValueError):
        outer.members(scenes,ids+[48],'A')
    with pytest.raises(ValueError):
        outer.members(scenes,ids+ids[:1],'C')


def test_remove_held_windows_and_future_depth_access():
    token = lambda i:'image_'+str(i)
    data = SimpleNamespace(split='train',foreground=None,ids=[2,3,10],
        rows={i:dict(token=token(i)) for i in (2,3,10)},
        depth={token(i):torch.tensor([i]) for i in (2,3,10)})
    sub = outer.Subset(data,[2,3],list(range(8)),torch.ones(18))
    assert set(sub.rows)=={2,3} and set(sub.depth)=={token(2),token(3)}
    with pytest.raises(KeyError):
        sub.batch([10])
    with pytest.raises(ValueError):
        outer.Subset(data,[3],list(range(7)),torch.ones(18))
    with pytest.raises(ValueError):
        outer.Subset(data,[2],list(range(1,7)),torch.ones(18))


def test_pool_counts_before_taking_mean_and_include_empty_classes():
    cm = np.zeros((5,18,18),dtype=np.int64)
    cm[:,7,7] = [10,20,30,40,50]
    cm[:,7,17] = [0,20,0,0,50]
    score = outer.measure(cm)
    assert score['miou_3d']==pytest.approx(100/17)
    assert score['miou_4d']==pytest.approx(75/17)
    assert score['ped_2s']==50
    assert score['no_truck_4d']==pytest.approx(75/16)
