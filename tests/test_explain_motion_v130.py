import numpy as np
import pytest

from tools.eval import explain_motion_v130 as e


def test_motion_and_pose_errors_transform_to_same_target_axes():
    pose = np.array([[0., -1., 1.], [1., 0., 2.], [0., 0., 1.]])
    # The real center moves 2 m to the right in anchor coordinates. The
    # predicted ego transform introduces an additional 1 m error along y.
    result = e.errors(np.array([0., 0.]), np.array([2., 0.]), np.array([1., 3.]),
                      pose, np.array([2., 0.]), np.array([[4., 0.], [2., 0.]]))
    assert result['ego_m'] == 1.
    assert result['motion_m'] == .5
    assert result['combined_m'] == .5
    assert result['stationary_m'] == 1.
    assert result['reverse_m'] == 2.5
    assert result['past_cv_m'] == 1.
    assert result['interaction_m2'] == -1.
    assert result['combined_m2'] == pytest.approx(
        result['motion_m2']+result['ego_m2']+result['interaction_m2'])


def test_parked_false_motion_is_separate_from_rounding_and_ego_drift():
    origin = np.zeros(2)
    v = np.array([[0., .2], [0., 1.]])
    r = e.errors(origin, origin, origin, np.eye(3), origin, v)
    assert r['motion_m'] == pytest.approx(.3)
    assert r['rounded_m'] == pytest.approx(.2)
    assert r['ego_m'] == 0. and r['stationary_m'] == 0.
    assert r['shifted_pct'] == 50.


def test_error_pooling_preserves_equal_instance_weights():
    first = dict(scene='scene-0061', fold='A', ego='turn', anchor=2, category=4, status='moving',
                 speed='fast', turn='turn', track='t', pillars=90, **{k:1. for k in e.VALUES})
    second = dict(first, anchor=3, pillars=10, combined_m=5.)
    out = next(r for r in e.pooled([first, second]) if r['scope']=='all')
    assert out['combined_m'] == 3.
    assert out['tracks'] == 1 and out['instances'] == 2 and out['pillars'] == 100


def test_track_balance_compares_one_vote_per_track_after_seed_averaging():
    def hits(track, anchor, voxels, base, forward):
        return dict(scene='scene-0061', category='4', status='moving', region='entered',
                    track=track, anchor=str(anchor), voxels=str(voxels),
                    fixed_flux=str(base), forward=str(forward), reverse='0', unsigned='0')
    seed0 = [hits('x',2,40,3,8), hits('x',3,40,0,4), hits('y',2,20,4,1)]
    seed1 = [hits('x',2,40,3,4), hits('x',3,40,0,2), hits('y',2,20,4,3)]
    out = next(r for r in e.track_balance([seed0,seed1]) if r['scope']=='all' and r['control']=='fixed_flux')
    assert out['tracks'] == 2 and out['wins']==1 and out['losses']==1 and out['ties']==0
    assert out['delta_hits']==4 and out['pooled_pct']==4.
    assert out['drop_one_min_pct']==-10. and out['drop_one_max_pct']==7.5
    assert out['mean_track_pct']==-1.25
    with pytest.raises(ValueError):
        list(e.track_balance([seed0,seed1[:-1]]))
    with pytest.raises(ValueError):
        list(e.track_balance([seed0,seed1+[seed1[-1]]]))
