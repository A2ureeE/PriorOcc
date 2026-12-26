import numpy as np
import pytest

from tools.eval import summarize_motion_v130 as s


def row(scene, voxels, base, forward, reverse, unsigned):
    return dict(scene=scene, fold=s.m.SCENES[scene], anchor='1', ego='turn', category='4',
                track=scene, speed='fast', turn='straight', status='moving', region='entered',
                voxels=str(voxels), current='5', active='3', shifted='2', better='2', worse='1',
                true_m='3.0', epe_m='2.5', reverse_m='4.0', fixed_flux=str(base),
                forward=str(forward), reverse=str(reverse), unsigned=str(unsigned))


def test_unequal_scene_sizes_pooled_before_seed_averaging():
    rows = [row('scene-0061', 1, 1, 0, 1, 1), row('scene-0655', 9, 2, 6, 0, 5)]
    out = list(s.regions(rows))
    a = next(r for r in out if r['scope']=='fold-A')
    assert (a['voxels'], a['tracks'], a['instances']) == (10, 2, 2)
    assert a['forward_pct'] == 60.
    assert a['delta_reverse'] == 50.
    assert a['delta_base'] == 30.
    assert a['direction_pct'] == pytest.approx(200./3)
    assert a['selected_pct'] == 60.
    assert next(r for r in out if r['scope']=='without-scene-0655')['delta_base'] == -100.


def test_entry_scoring_includes_missed_sources():
    a = row('scene-0061', 10, 1, 2, 0, 0)
    b = row('scene-0655', 30, 0, 0, 0, 0)
    b.update(current='0', active='0', shifted='0', better='0', worse='0', true_m='', epe_m='', reverse_m='')
    out = next(r for r in s.regions([a,b]) if r['scope']=='all')
    assert out['epe_m'] == 2.5
    assert out['forward_pct'] == 5.
    assert out['frames_with_selected'] == 1
    assert out['voxels'] == 40


def test_per_seed_means_require_equal_ground_truth_support():
    rows = [dict(scope='all', category=4, mode='forward', gt=20, tp=12),
            dict(scope='all', category=4, mode='forward', gt=20, tp=13)]
    out = list(s.average([[rows[0]], [rows[1]]], ('scope','category','mode')))
    assert out == [dict(scope='all', category=4, mode='forward', gt=20, tp=12.5)]
    with pytest.raises(ValueError):
        list(s.average([[rows[0]], [dict(rows[1], gt=19)]], ('scope','category','mode')))
    with pytest.raises(ValueError):
        list(s.average([[rows[0]], [dict(rows[1], mode='fixed_flux')]], ('scope','category','mode')))


def test_pooled_tp_fp_use_raw_matrices_and_match_local_transitions():
    hist = np.zeros((2, 4, 18, 18), dtype=np.int64)
    hist[:, :, 4, 4] = 10
    hist[0, :, 4, 17] = 1
    hist[0, 1, 4, 4] = 11
    hist[0, 1, 4, 17] = 0
    hist[1, :, 17, 4] = 5
    hist[1, 1, 17, 4] = 4
    hist[1, 1, 17, 17] = 1
    edits = np.zeros((2, 2, 4, 4), dtype=np.int64)
    edits[0, 0, 1, 0] = edits[1, 0, 1, 3] = 1
    frames = [dict(scene=scene, fold='A', ego='slow') for scene in s.m.FOLDS['A']]
    out = list(s.metrics(hist, frames, edits))
    a = next(r for r in out if r['scope']=='all' and r['category']==4 and r['mode']=='forward')
    assert (a['tp'], a['fp'], a['delta_tp'], a['delta_fp']) == (21, 4, 1, -1)
    b = next(r for r in out if r['scope']=='without-scene-0061' and r['category']==4 and r['mode']=='forward')
    assert (b['tp'], b['fp'], b['delta_tp'], b['delta_fp']) == (10, 4, 0, -1)


def test_predeclared_rule_requires_each_fold_to_beat_both_controls():
    rows = [row(name, 10, 2, 4, 1, 2) for name in s.m.SCENES]
    occ = [dict(scope='all', category=4, mode='forward', delta_tp=0, delta_fp=-15)]
    assert s.criterion(occ, list(s.regions(rows)))['passed']
    for r in rows:
        if r['fold'] == 'B':
            r['unsigned'] = r['forward']
    check = s.criterion(occ, list(s.regions(rows)))
    assert check['entered_pooled'] and check['reverse_folds']==3 and check['unsigned_folds']==2
    assert not check['passed']


def test_velocity_weights_are_by_track_frame():
    a = dict(scene='scene-0061', subset='all', category='4', status='moving',
             tracks='1', track_frames='2', pillars='20', **{k:'1' for k in s.VELOCITY})
    b = dict(a, scene='scene-0655', track_frames='6', pillars='12', epe_mps='5')
    total = next(r for r in s.velocity([a,b]) if r['scope']=='all')
    assert total['tracks']==2 and total['track_frames']==8 and total['pillars']==32
    assert total['epe_mps']==4.


def test_audit_validates_actual_epochs_against_external_frame_log():
    scenes = sorted(s.m.SCENES)
    frames = [dict(scene=name, anchor=str(i), step=str(k)) for i,name in enumerate(scenes) for k in (0,1)]
    train = [i for i,name in enumerate(scenes) if name not in s.m.FOLDS['C']]
    protocol = dict(fold='C', train=train, train_anchors=train, epochs=6)
    record = s.audit_updates(protocol, train[::-1]*6, frames)
    assert record['training_frames'] == 4 and record['updates'] == 24
    with pytest.raises(ValueError):
        s.audit_updates(protocol, train*5+[train[0]]*4, frames)
    with pytest.raises(ValueError):
        s.audit_updates(protocol, train*5, frames)
    with pytest.raises(ValueError):
        s.audit_updates(dict(protocol, train_anchors=train[:-1]), train*6, frames)
    other = [i for i,name in enumerate(scenes) if name not in s.m.FOLDS['B']]
    with pytest.raises(ValueError):
        s.audit_updates(dict(protocol, train=other), other*6, frames)
