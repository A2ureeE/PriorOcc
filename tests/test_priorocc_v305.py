import numpy as np
import pytest
from tools.eval import halo_v305 as halo


def track(ids):
    n = len(ids)
    rng = np.random.default_rng(305)
    return halo.fast.hist.Track(np.asarray(ids,'i8'),rng.normal(size=(n,2)),rng.normal(size=(n,2)),np.ones(n)*.75)


def packet():
    return np.zeros((200,200,25),'f2')


def test_empty_corner_and_maximum():
    for x in ([],[0],[199,39800,39999],np.arange(40000)):
        now = track(x)
        expanded = halo.expand(now,packet(),len(x)<40000)
        if len(x)==40000:
            for a,b in zip(now,expanded):
                np.testing.assert_array_equal(a,b)
        elif len(x)==1:
            np.testing.assert_array_equal(expanded.site,np.array([0,1,200,201]))


def test_ignore_other_confident_regions_and_resolve_ties():
    p = packet()
    p[0,0,0] = 2
    p[1,1,0] = -0.
    now = track([1,401])
    result = halo.expand(now,p,True)
    assert 0 not in result.site and 201 in result.site
    np.testing.assert_array_equal(result.velocity[result.site==201][0],now.velocity[0])
    now.weight[1] = 1.
    result = halo.expand(now,p,True)
    np.testing.assert_array_equal(result.velocity[result.site==201][0],now.velocity[1])


def test_motion_activation_matches_the_original_equation():
    tr = track([1,203,404,607])
    tr.weight[:] = np.array([0.,.1,.6,1.])
    out = halo.continuation(tr,.53,np.zeros(4))
    np.testing.assert_array_equal(out.weight,tr.weight)
    out = halo.continuation(tr,.53,np.array([np.log(2.),0.,0.,0.]))
    np.testing.assert_allclose(out.weight,2*tr.weight/(1+tr.weight))
    out = halo.expand(out,packet(),True)
    assert out.weight.min()==0. and out.weight.max()==1.


def test_unregistered_input_is_rejected():
    for pos in ([-1],[40000],[2,1],[3,3]):
        with pytest.raises(ValueError):
            halo.expand(track(pos),packet())
    with pytest.raises(ValueError):
        halo.expand(track([1]),packet().astype('f4'))
    tr = track([2])
    tr.weight[0] = np.nan
    with pytest.raises(ValueError):
        halo.expand(tr,packet())
