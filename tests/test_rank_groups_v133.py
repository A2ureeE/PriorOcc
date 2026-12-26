"""The rank transfer uses no held-out teacher and never changes group mass."""
import numpy as np
import pytest
import torch

from tools.eval import rank_groups_v133 as r


@pytest.mark.parametrize('group', [r.LIGHT, r.v.SHARED])
def test_every_subgroup_order_has_exact_value_and_class_guards(group):
    rng = np.random.default_rng(139)
    base = rng.dirichlet(np.ones(17), 500).astype(np.float32)
    other = rng.dirichlet(np.ones(17), 500).astype(np.float32)
    keep_base, keep_other = base.copy(), other.copy()
    result = r.rerank(base, other, group)
    np.testing.assert_array_equal(base, keep_base)
    np.testing.assert_array_equal(other, keep_other)
    np.testing.assert_array_equal(np.sort(result, axis=1), np.sort(base, axis=1))
    outside = [k for k in range(17) if k not in group]
    np.testing.assert_array_equal(result[:, outside], base[:, outside])
    before, after = base.argmax(1), result.argmax(1)
    np.testing.assert_array_equal(np.isin(before, group), np.isin(after, group))
    np.testing.assert_array_equal(np.isin(before, r.t.cs.DYNAMIC), np.isin(after, r.t.cs.DYNAMIC))
    np.testing.assert_array_equal(np.argsort(-result[:, group], axis=1),
                                  np.argsort(-other[:, group], axis=1))
    np.testing.assert_allclose(result[:, group].sum(1), base[:, group].sum(1), atol=2.e-7)
    assert (after != before).any()


def test_ties_with_outside_class_freeze_whole_cell_and_internal_ties_use_class_ids():
    base = np.zeros((2, 17), dtype=np.float32)
    base[0, [3, 7, 4]] = [.4, .4, .2]
    base[1, [3, 7, 4]] = [.1, .6, .3]
    other = np.zeros_like(base)
    other[:, [2, 7]] = .5
    out = r.rerank(base, other, r.LIGHT)
    np.testing.assert_array_equal(out[0], base[0])
    np.testing.assert_array_equal(out[1, [2, 7, 3]], base[1, [7, 4, 3]])
    assert out[1].argmax() == 2
    with pytest.raises(ValueError):
        r.rerank(base, other[:, :16], r.LIGHT)


def test_swap_is_feature_only_and_protects_every_original_heavy_decision():
    weights = {name: torch.zeros(17, 257) for name in r.v.ARMS}
    weights['coarse'][[3, 4, 7, 10], -1] = torch.tensor([3., 2., 1., .5])
    weights['within'][7, -1] = 10.
    weights['within_row'][4, -1] = 10.
    weights['within_wrong'][2, -1] = 10.
    pred, sources = r.predict(weights, [torch.ones(2, 3, 5, 256)])
    assert set(pred) == set(r.ARMS) and len(sources) == 4
    assert (pred['coarse'].argmax(1) == 3).all()
    assert (pred['rank'].argmax(1) == 3).all()
    assert (pred['rank_six'].argmax(1) == 7).all()
    assert pred['rank'][0, 7] == pred['coarse'][0, 4]
    assert pred['rank_wrong'][0, 2] == pred['coarse'][0, 4]
