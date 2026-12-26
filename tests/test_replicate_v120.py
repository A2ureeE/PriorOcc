import io
from pathlib import Path

import numpy as np
import pytest

from tools.eval import replicate_v120 as r


def test_panel_accepts_external_folders_and_compares_the_first_to_each_reference():
    dirs = list(map(Path, ['incoming/variant', 'previous/base', 'local/shift']))
    assert r.panel(dirs) == (dirs, [('variant', 'base'), ('variant', 'shift')])
    with pytest.raises(ValueError, match='distinct'):
        r.panel(dirs + [Path('other/base')])
    with pytest.raises(ValueError, match='explicit'):
        r.panel(dirs, include_v111=True)
    folders, pairs = r.panel([], include_v111=True)
    assert len(folders) == 9 and len(pairs) == 26 and ('v111_joint', 'v96_both') in pairs


def test_fixed_classes_and_temporal_mean_are_distinct_from_merging_steps():
    counts = np.zeros((2, 5, 18, 18), dtype=np.int64)
    counts[:, 0, 7, 7], counts[:, 0, 7, 17], counts[:, 0, 17, 7] = 4, 3, 1
    counts[:, 0, 11, 13] = 2
    counts[:, 1, 7, 7], counts[:, 2:, 7, 17] = 1, 1000
    np.testing.assert_allclose(r.miou(counts), [[50/17, 25/17]] * 2)
    np.testing.assert_allclose(r.iou(counts)[:, 0, 17], [60., 60.])
    assert np.all(r.iou(counts)[:, :, 2] == 0.)


def test_decomposition_is_symmetric_exact_and_keeps_zero_support():
    rng = np.random.default_rng(120)
    a = rng.integers(0, 40, (7, 2, 5, 18, 18))
    a[..., 2, :] = 0
    a[..., :, 2] = 0
    b = a.copy()
    b[..., :, 3:17] = np.flip(b[..., :, 3:17], -1)
    parts = r.contributions(a, b)
    np.testing.assert_allclose(parts, -r.contributions(b, a), atol=1e-12)
    np.testing.assert_allclose(parts.sum(0), r.iou(a.sum(0)) - r.iou(b.sum(0)), atol=1e-12)
    assert not parts[..., 2].any()
    # All changes are semantic only.
    assert not parts[..., -1].any()


def test_scene_swap_exchanges_both_seeds_all_times_then_repools():
    left = np.zeros((len(r.IDS), 2, 5, 18, 18), dtype=np.int64)
    right = np.zeros_like(left)
    for n, ids in enumerate(r.SCENES.values()):
        j = r.INDEX[ids[0]]
        left[j, :, :, 0, 0] = right[j, :, :, 0, 17] = 10**n
    permutations = dict(r.swap_scenes(left, right))
    assert len(permutations) == 16
    np.testing.assert_allclose(permutations['0000'], 100/17)
    np.testing.assert_allclose(permutations['0001'], (111 - 1000) * 100 / (1111 * 17))
    np.testing.assert_allclose(permutations['1110'], -permutations['0001'])


def test_window_purge_uses_anchor_times_and_never_leaks_between_scenes():
    args = 'scene-0553', 79, 88
    target = r.window_mask(*args, False)
    purged = r.window_mask(*args, True)
    assert target.sum() == 10*5
    assert not purged[r.INDEX[78]].any()
    assert purged[r.INDEX[90], 0] and not purged[r.INDEX[91], 0]
    assert purged[r.INDEX[94], 4] and not purged[r.INDEX[95], 4]
    assert not purged[r.INDEX[91], 0] and purged[r.INDEX[91], 1]
    with pytest.raises(ValueError):
        r.window_mask('scene-0553', 78, 88, False)
    counts = np.zeros((len(r.IDS), 2, 5, 18, 18), dtype=np.int64)
    counts[..., 12, 12] = 1
    counts[r.INDEX[93], :, 4, 12, 17] = 100
    values = r.leave_windows(counts, [args])
    assert values[0, 0, 1] < values[0, 1, 1]
    assert values[0, 0, 0] == values[0, 1, 0]


def test_read_counts_enforces_pairing(monkeypatch):
    header = ','.join(r.HEADER) + '\n'
    values = ','.join(['1'] + ['0'] * 323)
    first = f'0,scene-0103,39,39,current,0,{values}\n'
    for data, reason in [
            (header + first + first, 'duplicate'),
            (header + first.replace('39,39', '39,40'), 'Invalid'),
            (header + first, 'Missing frame'),
            (header.replace('gt1_pred1,', 'gt1_pred2,') + first, 'order'),
            (header + first + first.replace('current,0,1,', 'fixed_flux,0,2,'), 'support')]:
        monkeypatch.setattr(r.gzip, 'open', lambda *args: io.StringIO(data))
        with pytest.raises(ValueError, match=reason):
            r.read_counts('toy', {})


def test_spatial_scan_matches_brute_force_including_ties_and_edges():
    grid = np.random.default_rng(120).integers(-5, 6, (20, 30))
    for n in (1, 5, 10, 20):
        values = [(grid[x:x+n, y:y+n].sum(), x, y)
                  for x in range(21-n) for y in range(31-n)]
        _, x, y = max(values, key=lambda t: t[0])
        assert r.max_square(grid, n) == (x, y)
    assert r.max_square(np.zeros((10, 10)), 3) == (0, 0)
    with pytest.raises(ValueError):
        r.max_square(grid, 21)


def test_region_rescoring_removes_all_labels_in_the_frozen_square():
    archive = np.zeros((len(r.IDS), 2, 5, 18, 18), dtype=np.int64)
    archive[0, 0, :, 7, 7] = 50
    archive[r.INDEX[79], 0, :, 7, 17] = 50
    scene = np.zeros((5, 18, 18), dtype=np.int64)
    scene[:, 7, 17] = 25
    scene[:, 12, 12] = 3
    box = scene.copy()
    box[:, 12, 12] -= 2
    row, = r.region_rows('toy', 0, archive, scene, [box], [('gt', 10, 107, 83)], 'scene-0553')
    assert row['archive_3d'] == pytest.approx(50/17)
    assert row['hybrid_4d'] == pytest.approx((100 + 100*50/75) / 17)
    assert row['removed_4d'] == pytest.approx(200/17)
    assert row['box_tp_3d'] == 1 and row['scene_tp_3d'] == 3
    assert (row['x_min_m'], row['y_min_m']) == (2.8, -6.8)
