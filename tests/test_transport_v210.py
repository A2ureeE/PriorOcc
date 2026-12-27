"""The inference adapter works without a trained model or a learned head."""
import numpy as np
import pytest
import torch

from tools.eval import transport_v210 as api
from tools.eval import surface_v210 as ref


def vehicle(y):
    x = torch.zeros(api.GRID)
    x[...,17] = 1.
    x[99:102,:,3,11] = .95
    x[99:102,:,3,17] = .05
    region = x[99:102,y:y+6,3:6]
    region[...,11] = 0.
    region[...,4] = .8
    region[...,17] = .2
    return x


def test_two_views_and_controls_match_reference_on_ground():
    now,old = vehicle(100),vehicle(96)
    a,b = api.encode(now),api.encode(old)
    t = np.eye(3)
    pair = api.link(a,b,t,.5)
    assert pair[0].velocity[0,1] > 3. and pair[1].age==.5
    for view,x,other,k in [(pair[0],now,old,1),(pair[1],old,now,1),(pair[0],now,old,2)]:
        reference = ref.actions(x,other,ref.flow.View(*view[:3],len(view.velocity),view.age),
                                torch.arange(40000),k)
        for mode,name in [('forward','cover'),('reverse','cover_reverse'),('unsigned','cover_unsigned')]:
            got = api.move(x,other,view,t,k,direction=mode)
            gold = reference[name]
            assert torch.equal(got.index,gold[0]) and torch.equal(got.values,gold[1])
            assert got.info==gold[2]
    patches = api.forecast(now,old,t,.5,current=a,previous=b)
    assert patches[2][1] is None
    shifted = api.replace(now,patches[1][0])
    # At y=100 both observations only saw a vehicle. At y=102 the previous
    # observation independently saw the ground now exposed by the vehicle.
    assert shifted[100,100,3].argmax()==17
    assert shifted[100,102,3].argmax()==11 and shifted[100,109,3].argmax()==4
    assert now[100,100,3].argmax()==4 and torch.allclose(shifted.sum(-1),torch.ones_like(shifted[...,0]))


def test_pose_compensates_motion_descriptor_interfaces_and_fallback():
    x,y = vehicle(100),vehicle(96)
    t = np.eye(3)
    t[1,2] = 1.6
    got = api.forecast(x,y,t,.5,current=api.encode(x,lambda u:torch.ones(len(u),3)),
                       previous=api.encode(y,np.ones((200,200,3))))
    assert all(q is None or q.info['debit']==0 for pair in got.values() for q in pair)
    assert api.forecast(x,None,None,None)=={1:(None,None),2:(None,None)}
    with pytest.raises(ValueError,match='time gap'):
        api.forecast(x,y,t,0.)
    with pytest.raises(ValueError,match='descriptor'):
        api.encode(x,np.zeros((3,7)))


def test_sparse_warp_is_exact_at_borders_and_for_non_cardinal_poses():
    a = np.pi/180*13.8
    t = np.array([[np.cos(a),-np.sin(a),1.8],[np.sin(a),np.cos(a),-.16],[0.,0.,1.]])
    x = torch.arange(40000)[::7]
    for pose,actual in zip((t,np.linalg.inv(t)),ref.context_maps(t)):
        assert torch.equal(api._lookup(x,pose),actual[x])
