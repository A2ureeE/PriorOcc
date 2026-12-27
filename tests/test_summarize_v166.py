"""Verify signed crossed effects, shared support, aggregation and error decomposition."""
from copy import deepcopy

import numpy as np
import pytest

from tools.eval import summarize_v166 as audit


def test_effects_require_complete_cross_and_positive_sign_means_enabled():
    data = dict(reflect=np.array([17.]), raymean=np.array([8.]),
                nopair=np.array([9.]), mean_nopair=np.array([5.]))
    change = audit.contrasts(data)
    assert {k: v.item() for k, v in change.items()} == dict(
        assign_given_pair=9., assign_without_pair=4., pair_given_assign=8.,
        pair_given_mean=3., assign_main=6.5, pair_main=5.5, interaction=5.,
        both_minus_neither=12.)
    del data['nopair']
    with pytest.raises(ValueError, match='four'):
        audit.contrasts(data)


def toy_bank():
    bank = {key: np.zeros((2, 4, 5, 18, 18), np.int64) for key in audit.ARMS}
    for i, cm in enumerate(bank.values()):
        cm[..., 7, 17] = 6
        cm[..., 17, 17] = 1
        # A high-count scene with occasional false positives on the second seed.
        cm[:, 0, :, 7, 17] = 76+i
        cm[:, 0, :, 7, 7] = 24-i
        cm[1, 0, :, 17, 17] = 0
        cm[1, 0, :, 17, 7] = 1
        # Last horizon has unusual behaviour independent of the 3D score.
        cm[:, 2, 4, 7, 17] = i
        cm[:, 2, 4, 7, 4] = 6-i
    return bank


def test_full_scene_pool_before_seed_mean_and_leave_one_out():
    tables = audit.tables(toy_bank())
    rows = [r for r in tables['effects'] if r['name'] == 'assign_given_pair'
            and r['time'] == 'current' and r['seed'] == 'mean']
    all_rows = {r['subset']: r for r in rows}
    assert all_rows['all']['miou17'] == pytest.approx(.5*(100/118+100/119)/17)
    assert all_rows['without_scene-0103']['miou17'] == 0.
    assert all_rows['scene-0103']['miou17'] == pytest.approx(.5*(1+100/101)/17)
    stability = next(r for r in tables['stability'] if r['name'] == 'assign_given_pair'
                     and r['time'] == 'current' and r['seed'] == 'mean')
    assert stability['joint_total'] == 68
    assert stability['joint_positive'] == 3*16
    assert stability['omit_scene_positive'] == 3
    assert stability['joint_min'] == 0.


def test_averaging_future_times_not_counts_and_missing_labels_stays_fixed_17():
    cm = toy_bank()['reflect']
    cm[0, 0, 4, 7, 7] = 50
    cm[0, 0, 4, 7, 17] = 50
    fields, values = audit.measurements(cm.sum(1))
    assert fields[0] == 'miou17'
    assert values.shape == (2, 6, 25)
    assert values[0, 1, 0] == pytest.approx((24*3+50)*100/(118*17*4))
    assert values[0, 0, 0] == pytest.approx(2400/(118*17))
    assert values[:, :, fields.index('truck')].max() == 0.
    with pytest.raises(ValueError, match='horizons'):
        audit.horizons(cm.sum(1)[:, :4])


def test_class_error_contributions_and_seed_compensation():
    bank = toy_bank()
    bank['raymean'][0, 0, 2, 7, 4] = 9
    bank['raymean'][0, 0, 2, 7, 17] -= 9
    tables = audit.tables(bank)
    direct = {(r['name'], r['seed'], r['time']): r for r in tables['effects']
              if r['subset'] == 'all' and r['name'] in audit.DIRECT}
    assert len(tables['contributions']) == 18*len(direct)
    for r in tables['contributions']:
        target = direct[r['name'], r['seed'], r['time']][r['label']]
        assert r['delta'] == pytest.approx(target, abs=1.e-10)
        assert sum(r[k] for k in audit.ERRORS) == pytest.approx(target, abs=1.e-10)


def case():
    files = {f: f for f in ('protocol_v150.py', 'priorocc_camera_core.py', 'eval_real_nuscenes_v7.py',
                            'priorocc_student_inputs.py', 'rgb_archive.py')}
    record = dict(batches=52, actual_samples=206, loss=1., loss_depth=1.,
                  loss_visible=1., loss_temporal=1., loss_pair=.1, v166_mean=1.,
                  seconds=20., peak_mib=4000)
    return dict(mode='raymean', seed=0, fold=5, details=dict(experiment='v166', runner='hash', files=files),
                epochs=6, model='Real_v96_both', batch=4, samples=4096, train_anchors=206,
                train_scenes=['scene-'+s for s in ('0061','0655','0757','1077','1094','1100')],
                use_history=True, ego='acceleration', teacher=None, temporal_objective='independent',
                training=[dict(record, epoch=i+1) for i in range(6)], training_code='hash',
                backbone_origin='rgb', spatial_origin='s', route_origin='r', windows='w',
                initial_lr=[1.e-5], core_code='same', sha256='model')


def test_provenance_checks_distinguish_arms_and_origin():
    m = case()
    seedbook = {}
    audit.verify(m, 'raymean', 0, seedbook)
    bad = deepcopy(m)
    bad['training'][2]['v166_mean'] = 0.
    with pytest.raises(ValueError, match='loss'):
        audit.verify(bad, 'raymean', 0, seedbook)
    with pytest.raises(ValueError, match='initialization'):
        audit.verify(dict(m, route_origin='other'), 'raymean', 0, seedbook)
    with pytest.raises(ValueError, match='loss'):
        audit.verify(dict(m, mode='mean_nopair'), 'mean_nopair', 0, seedbook)
    bad = deepcopy(m)
    bad['details']['runner'] = 'different'
    with pytest.raises(ValueError, match='Implementation'):
        audit.verify(bad, 'raymean', 0, seedbook)
