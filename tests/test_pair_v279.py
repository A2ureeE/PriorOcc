import numpy as np
import pytest
from tools.eval import pair_v279 as p


def one(x,y=90,axis=0):
    packet = dict(labels=np.full((4,200,200,16),17,dtype='uint8'),
                  peak=np.zeros((4,200,200,8),'f'),
                  height=np.zeros((4,200,200,16),'f'),
                  rgb=np.zeros((100,100,6),'f'),
                  prior=np.zeros((2,100,100,17),'f'))
    if x is not None:
        packet['labels'][:,x,y,4:8] = p.ACTORS[axis]
        packet['peak'][:,x,y,axis] = 1.
        packet['height'][:,x,y,4:8] = 1.
    return p.regions(packet,'aligned')


def test_one_grid_step_motion_and_stationary_ego_cancellation():
    a,b,c = one(45),one(44),one(43)
    pose = np.eye(3)
    edge,lag = p.edges(a,b,pose,.5),p.edges(b,c,pose,.5)
    np.testing.assert_allclose(p.connect(edge)[0],[[.8,0]],atol=1.e-8)
    np.testing.assert_allclose(p.continuous(p.connect(edge),p.connect(lag),pose),[[.8,0]],atol=1.e-8)
    np.testing.assert_allclose(p.recover(edge,lag,pose),[[.8,0]],atol=1.e-8)
    pose[0,2] = .4
    np.testing.assert_allclose(p.connect(p.edges(a,b,pose,.5))[0],0.,atol=1.e-9)


def test_reversal_abstention_empty_and_incompatible_observations():
    a,b,z = one(45),one(44),one(None)
    pose = np.eye(3)
    edge,lag = p.edges(a,b,pose,.5),p.edges(b,a,pose,.5)
    np.testing.assert_allclose(p.continuous(p.connect(edge),p.connect(lag),pose),0.)
    np.testing.assert_allclose(p.recover(edge,lag,pose),0.)
    np.testing.assert_allclose(p.connect(p.edges(a,z,pose,.5))[0],0.)
    np.testing.assert_allclose(p.connect(p.edges(a,one(43,axis=1),pose,.5))[0],0.)
    np.testing.assert_allclose(p.recover(p.edges(a,z,pose,.5),p.edges(z,z,pose,.5),pose),0.)
    np.testing.assert_allclose(p.connect(p.edges(a,one(120),pose,.5))[0],0.)
    with pytest.raises(ValueError):
        p.edges(a,z,pose,0.)


def test_one_to_one_and_crossed_rigid_cycle():
    q = np.array([[.7,.2,.8],[.4,.7,.8],[.8,.1,.3]])
    i,j = p.reciprocal(q)
    np.testing.assert_array_equal(i,[0,2])
    np.testing.assert_array_equal(j,[2,0])
    pose = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    a = one(100,57)
    b = one(56,99)
    c = one(55,99)
    edge,lag = p.edges(a,b,pose,.5),p.edges(b,c,np.eye(3),.5)
    np.testing.assert_allclose(p.recover(edge,lag,pose),[[0,.8]],atol=1.e-8)
    np.testing.assert_allclose(p.continuous(p.connect(edge),p.connect(lag),pose),[[0,.8]],atol=1.e-8)
