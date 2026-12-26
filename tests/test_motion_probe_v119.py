import numpy as np
import pytest
import torch

from tools.eval import motion_probe_v119 as probe


def test_static_mass_beats_cancelling_alternatives():
    v = torch.tensor([[0., 0.], [2., 0.], [-2., 0.]])
    p = torch.tensor([[.2, .45, .35], [.1, .8, .1], [1., 0., 0.]])
    result = probe.spatial_median(p, v)
    torch.testing.assert_close(result, torch.tensor([[0., 0.], [2., 0.], [0., 0.]]),
                               atol=1.e-4, rtol=0)
    torch.testing.assert_close(result[:, :1], probe.spatial_median(p, v.flip(1))[:, 1:])


def test_constant_velocity_queries_the_earlier_world_location():
    # At t=0, -.5 and -1.5, x is 9, 8 and 6 cells. The candidate +.8 m/s
    # reaches both historical peaks, with the second one three cells back.
    images = torch.zeros(3, 10, 17, 17)
    images[:, -1] = 1.
    images[torch.arange(3), 0, 4, [9, 8, 6]] = 1.
    v = torch.tensor([[0., 0.], [.8, 0.], [-.8, 0.]])
    xy = torch.tensor([[9, 4], [3, 7]])
    past = [(images[1:2], .5), (images[2:], 1.5)]
    x = probe.volume(images[:1], past, xy, v)
    for index in (6, probe.WIDTH + 6):
        torch.testing.assert_close(x[0, :, index], torch.tensor([0., 1., 0.]))
    torch.testing.assert_close(x[:1], probe.volume(images[:1], past, xy[:1], v))
    short = probe.volume(images[:1], past[:1], xy, v)
    assert not short[:, :, probe.WIDTH:].any()
    with pytest.raises(ValueError):
        probe.volume(images[:1], [(images[1:2], -.5)], xy, v)


def test_invalid_history_forces_static_even_if_head_prefers_motion():
    v = probe.velocities()
    x = torch.zeros(3, len(v), 2 * probe.WIDTH)
    head = probe.Scorer(v)
    p = head(x)
    torch.testing.assert_close(p[:, 0], torch.ones(3))
    assert not p[:, 1:].any()
    torch.testing.assert_close(v[1:].sum(0), torch.zeros(2), atol=1.e-5, rtol=0)
    x[0, 0, 0] = float('nan')
    with pytest.raises(ValueError):
        probe.spatial_median(head(x), v)


def test_holdout_features_and_labels_cannot_change_fit():
    torch.set_num_threads(1)
    v = probe.velocities()
    x = torch.ones(6, len(v), 2 * probe.WIDTH)
    data = [dict(scene=scene, vx=1., vy=0., pillars=2) for scene in ('a', 'b', 'b')]
    m1 = probe.fit(x, data, 'a', v, 2, epochs=2)
    data[0].update(vx=20., vy=-10.)
    x[:2] = float('nan')
    m2 = probe.fit(x, data, 'a', v, 2, epochs=2)
    for a, b in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_frame_weighting_and_reverse_control():
    # One perfectly predicted frame with 3 pillars and one reversed frame
    # with 1 pillar have equal weight in the overall EPE and win rate.
    meta = [dict(scene='a', track_id='track', category=4, status='moving',
                 vx=2., vy=0., dt=.5, pillars=n, slow_ego=0) for n in (3, 1)]
    pred = np.array([[2., 0.]] * 3 + [[-2., 0.]])
    rows = list(probe.score(meta, {'probe': pred}, 0))
    summary = next(row for row in rows if row['scene'] == row['subset'] == 'all')
    assert summary['epe_mps'] == pytest.approx(2.)
    assert summary['forward_vs_reverse_pct'] == pytest.approx(50.)
    assert summary['move_pct'] == pytest.approx(100.)


def test_align_two_steps_composes_in_time_order():
    # A previous +X translation followed by a quarter turn now points +Y.
    a, b = torch.eye(4), torch.eye(4)
    a[0, 3] = .4
    b[:2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    frame = torch.zeros(1, 2, 200, 200)
    frame[0, 0, 100, 100] = 1.
    past = probe.align_history([(frame, 2., a), (frame, 1.5, torch.eye(4))], 2.5, b)
    assert [dt for _, dt in past] == [.5, 1.]
    assert past[0][0][0, 0, 100, 99].item() == pytest.approx(1., abs=1.e-4)
    assert past[1][0][0, 0, 101, 99].item() == pytest.approx(1., abs=1.e-4)


def test_interventions_do_not_mutate_original_or_domain_mask():
    x = torch.ones(3, 7, 2 * probe.WIDTH)
    y = probe.ablate(x, 'no_camera').reshape(3, 7, 2, probe.WIDTH)
    assert (y[..., -1] == 1.).all()
    assert not y[..., [4, 5, 10, 11, 16, 17, 22, 23, 24, 25]].any()
    assert not probe.ablate(x, 'drop_older')[..., probe.WIDTH:].any()
    prior = probe.ablate(x, 'no_prior').reshape(3, 7, 2, probe.WIDTH)
    context = probe.ablate(x, 'no_context').reshape(3, 7, 2, probe.WIDTH)
    assert not prior[..., [4, 5, 10, 11, 16, 17, 22, 23]].any()
    assert (prior[..., 24:] == 1.).all()
    assert not context[..., 24:26].any()
    assert (context[..., :24] == 1.).all()
    assert (x == 1.).all()


def test_forecast_centres_use_only_anchor_axes_and_fixed_steps():
    from types import SimpleNamespace
    pose = np.eye(4)
    pose[:2, :2] = [[0., -1.], [1., 0.]]
    boxes = {i: {'id': {'translation': [4., i, 0.]}} if i != 3 else {} for i in range(7)}
    # Only the anchor's pose is available; no future poses or timestamps.
    strata = SimpleNamespace(box=boxes, pose={2: pose})
    meta = [dict(scene='s', frame=2, track_id='id', category=4, status='stopped',
                 pillars=2, slow_ego=1, vx=0., vy=0., subcell=1)]
    methods = {'test': np.array([[2., 0.], [1., 0.]])}
    rows = list(probe.forecast(meta, methods, list(range(7)), [2], strata, 0))
    pooled = {r['step']: r for r in rows if r['scene'] == r['subset'] == 'all'}
    assert set(pooled) == {2, 3, 4}
    assert pooled[4]['static_epe_m'] == pytest.approx(4.)
    assert pooled[4]['epe_m'] == pytest.approx(1.)
    assert pooled[4]['reverse_epe_m'] == pytest.approx(7.)
