import numpy as np
import pytest
import torch
from tools.eval import match_v266 as m, sites_v266 as sites, measure_v266 as evaluation


def item(dx=0,dy=0,*,blank=False):
    fields = [torch.zeros(m.SIDE,m.SIDE,k) for k in (16,8,17,64)]
    if not blank:
        for x in fields:
            x[42+dx:46+dx,40+dy:43+dy,0] = .75
            x[42+dx:46+dx,41+dy:43+dy,1] = .45
    return m.Frame(*fields)


def test_translation_has_correct_sign_units_and_axes():
    torch.set_num_threads(1)
    p = m.solve(item(2,5),item(),np.eye(3),.5)
    for _,out in p.items():
        v = out.flow[44:48,45:48]
        torch.testing.assert_close(v,torch.tensor([3.2,8.]).expand_as(v),atol=1.e-4,rtol=1.e-4)
        assert torch.isfinite(out.evidence).all()
    reverse = m.solve(item(),item(2,5),np.eye(3),.5)
    torch.testing.assert_close(reverse['joint'].flow[42,40],torch.tensor([-3.2,-8.]))


def test_ego_compensation_stationarity_and_unseen():
    torch.set_num_threads(1)
    pose = np.eye(3)
    pose[:2,2] = [1.6,-2.4]
    a,b = item(2,-3),item()
    for x,y in zip(m.register(b,pose),a):
        torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-5)
    for x,y,t in [(a,a,np.eye(3)),(a,b,pose),(a,item(blank=True),np.eye(3))]:
        for key,out in m.solve(x,y,t,.5).items():
            assert not out.flow.count_nonzero(),key
            assert torch.isfinite(out.evidence).all()
    with pytest.raises(ValueError):
        m.solve(b,b,pose,0.)
    bad = np.eye(3)
    bad[0,0] = -1.
    with pytest.raises(ValueError):
        m.register(b,bad)


def test_gain_does_not_steal_a_static_clone():
    a,b = item(0,6),item()
    c = m.Frame(*(x+y for x,y in zip(a,b)))
    out = m.solve(c,b,np.eye(3),.5)
    assert out['joint'].flow.count_nonzero()==0
    assert out['gain'].flow.count_nonzero()==0


def test_road_witness_is_lower_visible_in_same_column_and_deduplicated():
    y = np.full((2,2,16),17)
    y[0,0,[2,3,6]] = 11
    y[1,0,6] = 12
    visible = np.ones_like(y,dtype=bool)
    visible[0,0,3] = False
    low,body = sites.witnesses(np.array([4,5,16,37,41]),y,visible)
    np.testing.assert_array_equal(low,[2])
    np.testing.assert_array_equal(body,[4])


def test_site_scoring_includes_unmatched_and_uses_both_grids():
    packet = dict(base=np.zeros((200,200,2)),flow=np.zeros((1,100,100,2)))
    packet['flow'][0,51,60,0] = 2.
    packet['base'][103,121,0] = -2.
    sel = np.array([103*3200+121*16+7,84,85,86])
    v = evaluation.gathered(packet,sel)
    scores = evaluation.metrics(v,[1.,0.],.5)
    np.testing.assert_allclose(scores[:,0],[1.,1.25,.75])
    np.testing.assert_allclose(scores[:,1],[0.,-.25,.25])
    np.testing.assert_allclose(scores[:,2],[0.,.25,-.25])
    np.testing.assert_allclose(scores[:,6],[0.,.25,.25])


def test_independent_object_and_scene_weighting():
    a,b,c = [dict(scene=sc,track=track) for sc,track in [('A','1'),('A','2'),('B','3')]]
    rows = [(a,1.),(a,3.),(b,1.),(c,9.)]
    assert evaluation.aggregate(rows,'track')==4.
    assert evaluation.aggregate(rows,'scene')==5.25
