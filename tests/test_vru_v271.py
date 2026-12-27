import numpy as np
import cv2
from tools.eval import overlap_v271 as slab, reach_v271 as proof, rays_v272 as optics


def test_exact_intersection_and_voxel_tangency():
    v = np.array([[0.,0.,0.],[.7,0,0],[.71,0,0],[.54,.54,0.],[0.,.87,0]])
    np.testing.assert_array_equal(slab.overlap(v,np.eye(3),[1.,1.,1.]),[1,1,0,1,0])
    a = np.pi/4
    R = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    np.testing.assert_array_equal(slab.overlap(v,R,[1.,1.,1.]),[1,1,1,1,1])
    assert not slab.overlap(np.array([[.62,.62,.5]]),R,[1.,1.,1.])[0]


def test_rigid_prior_body_and_abstaining_out_of_view():
    first = dict(translation=[1.,0.,0.],rotation=[1.,0.,0.,0.])
    now = dict(translation=[3.,4.,0.],rotation=[np.sqrt(.5),0.,0.,np.sqrt(.5)])
    point = proof.paired_world(np.array([[3.,5.,0.]]),first,now)
    np.testing.assert_allclose(point,[[2.,0.,0.]],atol=1.e-7)
    ids = proof.locate(np.array([[.2,.2,.2],[40.,2.,0.]]),np.eye(4))
    assert ids[1]==-1
    assert proof.present(np.full(proof.DIMS,2),ids,2).tolist()==[True,False]


def test_transverse_velocity_and_no_spurious_radial_signal():
    k = np.array([[1200.,0.,800.],[0.,1200.,450.],[0.,0.,1.]])
    cam = np.eye(4)
    cam[:3,:3] = np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    cam[:3,3] = [2.,3.,1.4]
    xyz = np.array([[22.,3.,1.],[21.,2.,2.],[9.,-1.,1.]])
    dt = .5
    v = np.array([[5.,0.,0.],[1.,2.,0.],[-3.,1.,0.]])
    old,_ = optics.to_pixels(xyz-v*dt,k,cam)
    normal,y = optics.tangent(xyz,k,cam,old,dt)
    np.testing.assert_allclose(y,(v[:,:2]*normal).sum(1),atol=1.e-8)
    assert abs(y[0])<1.e-8
    a,_ = optics.to_pixels(xyz,k,cam)
    _,z = optics.tangent(xyz,k,cam,a,dt)
    np.testing.assert_allclose(z,0.,atol=1.e-8)


def test_subpixel_correspondence_and_same_cost_registration_control():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(123)
    cur = (rng.random((256,704))*255).astype('uint8')
    old = np.roll(cur,2,axis=1)
    p = np.array([[244.,144.],[375.,88.],[422.,177.]],'f')
    target,good,cycle,_ = optics.follow(cur,old,p,p)
    assert good.all() and cycle.max()<.1
    np.testing.assert_allclose(target,p+[2.,0.],atol=.1)
    x = np.arange(16*44*17).reshape(16,44,17)
    xy = np.array([[0.,0.],[703.,255.]])
    np.testing.assert_allclose(optics.interp(x,xy),np.stack([x[0,0],x[-1,-1]]))
    np.testing.assert_allclose(optics.interp(x,xy,True),np.stack([x[0,22],x[-1,21]]))
