import numpy as np
import pytest

from tools.eval import summarize_v169 as stats


def box(scene='a',track='t',anchor=0,h=4,r=1):
    return dict(scene=scene,track=track,anchor=anchor,target_frame=anchor+4,step=4,cls=7,
                status='moving',static=0,target=5,entered=5,vacated=5,
                entered_natural_hit=h,entered_natural_occupied=h,
                vacated_natural_occupied=r,vacated_natural_hit=0,
                gate_wins_x2=25,class_wins_x2=30,mean_order_x2=1)


def test_joint_is_within_observation_product_and_exact_delta():
    first = stats.pair(box(h=3,r=1),'natural')
    second = stats.pair(box(h=4,r=3),'natural')
    assert np.allclose(first,[.6,.6,.2,0,.48,.5,.6,.5])
    assert np.allclose(second[:5],[.8,.8,.6,0,.32])
    parts = stats.contributions(second,first)
    assert np.allclose(parts,[.12,-.28])
    assert np.isclose(sum(parts),second[4]-first[4])
    assert not stats.paired(dict(box(),entered=0))
    assert not stats.paired(dict(box(),status='parked'))
    assert stats.paired(box())


def test_ambiguous_old_position_excludes_joint_only():
    rows = [box(),box(track='y')]
    stats.mark_aliases(rows,[dict(rows[0],voxel=2)])
    assert not stats.paired(rows[0]) and stats.paired(rows[1])
    assert rows[0]['vacated']==5
    with pytest.raises(ValueError):
        stats.mark_aliases(rows,[box(track='missing')])


def test_scene_and_track_balancing_and_missing_support():
    rows = [box(track='x'),box(track='x',anchor=1),box(track='y'),box(scene='b',track='z')]
    # Two anchor observations at x make track x = 1/2, then y = 1 and z = 0.
    values = np.array([[0.],[1.],[1.],[0.]])
    agg = stats.balance(rows,values,scenes=['a','b','c'])
    info,by_track = agg['all','track']
    assert info==(2,3,4,20,20,20)
    assert by_track[0]==.5
    assert agg['all','scene'][1][0]==.375
    assert agg['without:a','scene'][1][0]==0
    assert agg['without:b','track'][1][0]==.75
    assert agg['without:c','scene'][1][0]==.375
    assert ('c','track') not in agg
    assert not stats.balance([],np.zeros((0,2)),scenes=['a'])


def test_swap_keeps_only_other_tracks_in_same_anchor_and_class():
    rows = [box(track='x',h=5,r=0),box(track='y',h=2,r=5),box(track='z',h=3,r=3),
            box(track='p',anchor=2),dict(box(track='g'),cls=4),box('b')]
    valid,values = stats.swap(rows,'natural')
    assert valid==rows[:3]
    assert np.allclose(values,[[1.,.2,.8],[0.,.28,-.28],[.24,.3,-.06]])


def test_geometry_false_occupancy_and_class_averages():
    cm = np.zeros((18,18),int)
    cm[4,4],cm[4,17],cm[17,4],cm[17,17],cm[7,4] = 3,1,2,8,1
    metrics = dict(zip(stats.GLOBAL,stats.global_metrics(cm)))
    assert np.isclose(metrics['car'],3/7)
    assert np.isclose(metrics['miou17'],3/7/17)
    assert np.isclose(metrics['dynamic8'],3/7/8)
    assert np.isclose(metrics['geo'],4/7)
    assert np.isclose(metrics['false_occupied'],2/10)
    assert np.isclose(metrics['occupied'],6/15)


def test_two_seeds_average_after_verifying_support():
    data = {('reflect',0,'all'):((3,2),np.array([.4,.5])),
            ('reflect',1,'all'):((3,2),np.array([.5,.9])),
            ('paired',0,'all'):((3,2),np.array([.6,.7])),
            ('paired',1,'all'):((3,2),np.array([.1,.3]))}
    result = stats.compare(data,['reflect','paired'])
    assert np.allclose(result['reflect','avg','all'][1],[.45,.7])
    assert np.allclose(result['paired-reflect','avg','all'][1],[-.1,-.2])
    data['paired',1,'all'] = ((5,2),np.array([.1,.3]))
    with pytest.raises(ValueError):
        stats.compare(data,['reflect','paired'])


def test_verifier_rejects_per_frame_budget_drift_and_label_changes():
    matrix = np.zeros((18,18),np.int64)
    matrix[7,7],matrix[17,17] = 1,2
    ref = {('scene-0103',1,1+k,k):matrix.copy() for k in range(5)}
    counts = {g:{k:v.copy() for k,v in ref.items()} for g in stats.GATES}
    check = stats.verify_cm(counts,ref,ref,'paired')
    assert list(check.values())==[0]*5
    keys = list(ref)
    counts['budget'][keys[0]][17,[7,17]] += [1,-1]
    counts['budget'][keys[1]][7,[7,17]] += [-1,1]
    with pytest.raises(ValueError,match='budget'):
        stats.verify_cm(counts,ref,ref,'paired')
    counts['budget'] = ref
    counts['fixed'][keys[1]][[7,4],7] += [-1,1]
    with pytest.raises(ValueError,match='support'):
        stats.verify_cm(counts,ref,ref,'paired')


def test_decomposition_matches_weighted_change_for_multiple_seeds_and_gates():
    data,by = {},{}
    for m,i in (('reflect',1),('paired',2),('unpaired',3)):
        for seed in (0,1):
            rows = [box('scene-0103','x',0,i,seed),box('scene-0103','x',1,seed,i),
                    box('scene-0103','y',0,3,i),box('scene-0553','z',0,i+1,1)]
            for r in rows:
                for gate in ('fixed','budget'):
                    r.update({k.replace('_natural_',f'_{gate}_'):v for k,v in r.items()
                              if '_natural_' in k})
            by[m,seed] = rows
            for gate in stats.GATES:
                values = [stats.pair(r,gate) for r in rows]
                stats.fill(data,(m,seed,gate,2.,7),stats.balance(rows,values))
    scores = stats.compare(data,['reflect','paired','unpaired'])
    parts = stats.decompose(by,scores)
    assert len(parts)==3*3*3*7*2
    assert all(np.isclose(x.sum(),scores[k][1][4]) for k,(_,x) in parts.items())
