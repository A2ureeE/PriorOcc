from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import probe_source_motion as probe


def test_xyz_columns_and_alignment_use_previous_to_current(monkeypatch):
    monkeypatch.setattr(probe.bench, 'NX', 9)
    monkeypatch.setattr(probe.bench, 'NY', 7)
    monkeypatch.setattr(probe.bench, 'GRID_CFG', dict(x=(-1.8, 1.8, .4), y=(-1.4, 1.4, .4)))
    p = torch.zeros(9, 7, 16, 18)
    p[..., 17] = 1.
    p[5, 2, 8, [4, 7, 17]] = torch.tensor([.6, .1, .3])
    old = probe.columns(p)
    assert old.shape == (1, 3, 7, 9)
    delta = torch.eye(4)
    delta[0, 3] = -.4
    aligned, valid = probe.align(old, delta)
    torch.testing.assert_close(aligned[0, :, 2, 4], torch.tensor([.6, .1, .7]))
    assert valid[0, 0, 2, 4] and not valid[0, 0, 2, -1]


def test_moments_change_sign_for_mirrored_history_and_do_not_depend_on_site_selection():
    basis = probe.stencil('cpu')
    d, _ = basis
    assert d.shape == (360, 2) and torch.equal(-d, d.flip(0))
    now = torch.zeros(1, 3, 45, 45)
    now[0, 0, 20, 25] = 1.
    mask = torch.ones(1, 1, 45, 45, dtype=torch.bool)
    xy = torch.tensor([[25, 20]])
    def test_shift(dx, dy, sites=xy):
        old = torch.zeros_like(now)
        old[0, 0, 20-dy, 25-dx] = 1.
        return probe.features(now, old, mask, sites, basis)
    a = test_shift(2, 0)
    b = test_shift(-2, 0)
    c = test_shift(0, 2)
    torch.testing.assert_close(a[:, 0], b[:, 0])
    torch.testing.assert_close(a[:, 0], c[:, 0])
    torch.testing.assert_close(a[0], test_shift(2, 0, torch.tensor([[2, 5], [25, 20]]))[1])
    # Unmodulated car patch dot product on the 2-cell ring, signed XY.
    def vector(value):
        return value[0, 1].reshape(2, len(probe.RADII), 9, 3)[:, 1, 3, 0]
    assert vector(a)[0] > 0 and vector(a)[1] == 0
    torch.testing.assert_close(vector(b), -vector(a))
    torch.testing.assert_close(vector(c), vector(a).flip(0))
    static = probe.features(now, now, mask, xy, basis)
    torch.testing.assert_close(static[:, 0], static[:, 1])


def test_invalid_border_cannot_produce_direction_on_a_constant_field():
    now = torch.ones(1, 3, 45, 45)
    mask = torch.ones(1, 1, 45, 45, dtype=torch.bool)
    mask[:, :, :, :8] = False
    xy = torch.tensor([[0, 3], [10, 20], [23, 23]])
    result = probe.features(now, now, mask, xy, probe.stencil('cpu'))
    torch.testing.assert_close(result, torch.zeros_like(result), atol=1.e-6, rtol=0.)


def test_only_past_and_now_define_targets_in_anchor_axes_and_each_pillar_occurs_once():
    pose = np.eye(4)
    pose[:2, :2] = [[0., -1.], [1., 0.]]
    pose[:2, 3] = [13., -4.]
    a = dict(status='moving', class_id=4, translation=[13., -3.2, 0.])
    b = dict(a, status='parked')
    p = dict(a, translation=[13., -4., 0.])
    ids = np.ravel_multi_index(([103, 103, 104], [94, 94, 92], [5, 6, 8]), probe.support.SHAPE)
    tracks = {0: {}, 1: {k: (ids, None) for k in ['a', 'b', 'new']}}
    data = SimpleNamespace(pose={1: pose}, tracks=tracks.get,
                           box={0: {'a': p, 'b': p}, 1: {'a': a, 'b': b, 'new': a}})
    moving, parked, missing = list(probe.sites(data, 0, 1, .4, 'scene'))
    assert moving[0].tolist() == [[103, 94], [104, 92]]
    assert not moving[1]['old_visible'] and missing == (None, None)
    np.testing.assert_allclose([moving[1]['vx'], moving[1]['vy']], [2., 0.])
    assert parked[1]['vx'] == parked[1]['vy'] == 0.


def test_scene_holdout_and_track_frame_weight_do_not_depend_on_held_out_labels_or_size():
    x = torch.tensor([[[1.], [0.]], [[1.], [0.]]])
    y = torch.tensor([[2., 0.], [4., 0.]])
    ref = probe.fit(x, y, torch.ones(2))
    duplicated = probe.fit(x[[0, 1, 1, 1]], y[[0, 1, 1, 1]], torch.tensor([1., 1/3, 1/3, 1/3]))
    torch.testing.assert_close(duplicated, ref)
    features = x[:1, None].expand(6, 2, 2, 1).clone()
    meta = [dict(pillars=1, scene=f's{i}', vx=2., vy=0.) for i in range(6)]
    baseline, _ = probe.crossfit(features, meta)
    meta[0]['vx'] = -10.
    changed, weights = probe.crossfit(features, meta)
    assert len(weights) == 6
    np.testing.assert_allclose(changed[0], baseline[0])
    assert np.all(changed[1:, :, 0] < baseline[1:, :, 0])


def test_score_never_averages_opposing_pillar_velocities_before_computing_errors():
    a = dict(pillars=2, scene='A', vx=1., vy=0., dt=.5, status='moving', category=4,
             track_id='track', old_visible=1, in_range=1, subcell=0)
    b = dict(a, pillars=1, track_id='other')
    c = dict(a, pillars=1, track_id='idle', status='stopped', vx=0.)
    pred = np.array([[[3., 0.]], [[-1., 0.]], [[1., 0.]], [[1., 0.]]]).repeat(2, axis=1)
    rows = list(probe.score(pred, [a, b, c], 0))
    assert rows[0]['epe_mps'] == 2. and rows[0]['angle_deg'] == 90.
    assert rows[0]['forward_vs_reverse_pct'] == 50. and rows[0]['forward_vs_static_pct'] == 0.
    assert rows[0]['reverse_vs_static_pct'] == 50.
    assert rows[2]['false_move_pct'] == 100. and rows[2]['angle_deg'] is None
    summary = next(r for r in probe.summarize(rows) if r['scene'] == r['subset'] == 'all'
                   and r['status'] == 'moving' and r['method'] == 'history')
    assert summary['epe_mps'] == 1. and summary['track_frames'] == 2
