from types import SimpleNamespace
import pytest
import torch
from tools.eval import v180_margins as audit


def test_equal_margins_before_nonlinearity_can_differ_at_the_filter():
    m = torch.zeros(1,16,17,dtype=torch.double)
    m[0,1,3] = .4
    m[0,2,7] = .4
    rows = audit.measure(m)
    assert len(rows)==6
    for r in rows:
        if r['stage']=='element_log':
            assert min(r['total_pct'],r['class_l1_pct'],r['height_l1_pct']) > 1.
        else:
            assert r['class_l1_pct'] < 1.e-12 and r['height_l1_pct'] < 1.e-12
            assert r['table_l1_pct'] == pytest.approx(100.)


def test_coarse_and_global_interventions_differ_only_across_bands_here():
    m = torch.zeros(3,16,17)
    m[1,1,3] = .4
    m[1,5,7] = .8
    m[2,0,10] = .2
    rows = audit.measure(m)
    for r in rows:
        if r['mode']=='coarse_z':
            assert r['table_l1_pct'] < 1.e-5
        if r['mode']=='product_z' and r['stage']=='linear':
            assert r['table_l1_pct'] > 1.
            assert max(r['class_l1_pct'],r['height_l1_pct']) < 1.e-4


def test_opposite_biases_do_not_cancel_in_per_column_statistics():
    a = torch.zeros(2,16,17)
    a[0,0,0] = 1.
    a[1,1,1] = 1.
    x = audit.drift(a,a.flip(0))
    assert x['total_pct']==0
    assert x['class_l1_pct']==x['height_l1_pct']==x['table_l1_pct']==200.
    with pytest.raises(ValueError):
        audit.drift(a,-a)
    with pytest.raises(ValueError):
        audit.drift(a*0,a)


def test_selected_frames_are_prespecified_and_training_only():
    scenes = tuple('abcdef')
    ds = SimpleNamespace(training=True, ordered_scenes=scenes, ids=range(24),
                         scenes=[s for s in scenes for _ in range(4)])
    assert audit.anchors(ds) == [2,6,10,14,18,22]
    ds.training=False
    with pytest.raises(ValueError):
        audit.anchors(ds)
