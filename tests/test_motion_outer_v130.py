from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import motion_outer_v130 as m


def test_outer_split_partitions_and_rejects_other_scenes():
    scenes = [scene for pair in m.FOLDS.values() for scene in pair]
    rows = [dict(scene=scene, pillars=1, vx=1., vy=-1.) for scene in scenes]
    all_test = []
    for fold in m.FOLDS:
        train, test = m.split(rows, fold)
        assert len(train) == 4 and len(test) == 2
        assert not set(train) & set(test)
        all_test.extend(test)
    assert sorted(all_test) == list(range(6))
    with pytest.raises(ValueError):
        m.split(rows + [dict(scene='scene-0103')], 'A')


def test_two_held_scenes_cannot_affect_weights():
    torch.set_num_threads(1)
    v = m.probe.velocities()
    meta = [dict(scene=s, pillars=1, vx=1., vy=2.) for pair in m.FOLDS.values() for s in pair]
    x = torch.ones(len(meta), len(v), 2*m.probe.WIDTH)
    head = m.fit_velocity(x, meta, 'B', v, epochs=1)
    train, test = m.split(meta, 'B')
    x[test] = torch.nan
    for i in test:
        meta[i]['vx'] = float('nan')
    repeated = m.fit_velocity(x, meta, 'B', v, epochs=1)
    for a, b in zip(head.parameters(), repeated.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_ego_regimes_ignore_future_and_look_at_rotation():
    t = np.eye(4)
    t[0, 3] = .39
    assert m.ego_group(t) == 'slow'
    t[0, 3] = 1.
    assert m.ego_group(t) == 'straight'
    t[1, 0] = -.04
    assert m.ego_group(t) == 'turn'


def test_track_diagnostics_separate_past_speed_and_post_hoc_turns():
    def box(x, y):
        return {'x': {'translation': [x, y, 0.]}}
    strata = SimpleNamespace(box={1:box(-3., 0.), 2:box(0., 0.), 3:box(0., 3.)},
                             pose={2:np.eye(4)})
    assert m.motion_groups(strata, 2, 'x', 'moving', .5) == ('fast', 'turn')
    strata.box[3] = box(3., 0.)
    assert m.motion_groups(strata, 2, 'x', 'moving', .5) == ('fast', 'straight')
    strata.box[3] = box(.2, 0.)
    assert m.motion_groups(strata, 2, 'x', 'moving', .5) == ('fast', 'short')
    strata.box[1] = {}
    assert m.motion_groups(strata, 2, 'x', 'moving', .5) == ('missing_history', 'missing_history')
    strata.box[2] = {}
    assert m.motion_groups(strata, 2, 'x', 'moving', .5) == ('new', 'new')
    assert m.motion_groups(strata, 2, 'x', 'parked', .5) == ('parked', 'parked')


def test_paired_hits_and_false_positives_are_not_double_counted():
    y = np.array([4, 4, 17, 7])
    pred = np.array([[4, 17, 4, 7], [4, 4, 17, 7], [4, 17, 17, 4], [4, 17, 17, 7]])
    counts = m.transitions(y, pred, 4)
    assert counts[1].tolist() == [1, 0, 0, 1]
    assert counts[2].tolist() == [0, 0, 1, 1]
    assert counts[3].tolist() == [0, 0, 0, 1]


def test_report_uses_pooled_contingency_tables():
    h = np.zeros((2, 4, 18, 18), dtype=np.int64)
    h[0, :, 4, 4] = 9
    h[1, :, 4, 17] = 1
    h[1, :, 17, 4] = 2
    frames = [dict(scene='a', fold='A', ego='slow'), dict(scene='b', fold='A', ego='turn')]
    t = np.zeros((2, 2, 4, 4), dtype=int)
    out = next(row for row in m.report(h, frames, t)
               if row['scope'] == 'all' and row['category'] == 4)
    assert out['iou_pct'] == pytest.approx(75.)
    assert out['recall_pct'] == pytest.approx(90.)
    assert out['fp'] == 2


def test_heldout_route_supervision_is_never_sampled():
    # A training anchor and a held-out anchor. The held-out labels don't exist.
    ids = list(range(14))
    labels = {i: torch.zeros(1, 1, 2048, dtype=torch.uint8) for i in range(2, 7)}
    masks = {i: torch.ones_like(x, dtype=torch.bool) for i, x in labels.items()}
    d = SimpleNamespace(ids=ids, pack={'scenes':['s']*7 + ['t']*7},
                        strata=SimpleNamespace(labels=labels, masks=masks))
    data = [[] for _ in range(5)]
    rng = np.random.default_rng(0)
    train = SimpleNamespace(scene='s', j=2)
    held = SimpleNamespace(scene='t', j=9)
    m.sample_paths(d, held, {'s'}, rng, data)
    assert not any(data)
    d.pack['scenes'][6] = 't'
    with pytest.raises(ValueError):
        m.sample_paths(d, train, {'s'}, rng, data)


def test_region_summary_never_counts_same_track_across_frames_as_new_track():
    rows = [dict(scene='scene-0061', fold='A', ego='slow', category=4, status='moving',
                 region='entered', track='z', speed='fast', turn='straight', voxels=10,
                 fixed_flux=1, forward=3, reverse=0, unsigned=1) for _ in range(2)]
    row = next(r for r in m.region_summary(rows)
               if r['scope']=='all' and r['category']==4 and r['region']=='entered')
    assert row['tracks']==1 and row['instances']==2 and row['voxels']==20
    assert row['forward']==6 and row['fixed_flux']==2
