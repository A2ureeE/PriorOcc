import numpy as np

from tools.eval import shape_v174 as shape


def item(points,features):
    xy = np.array(points)
    n = len(xy)
    p = np.zeros((n,16,2),np.float32)
    p[:,3,0] = 1.
    label = np.full((n,16),17)
    label[:,3] = 4
    return shape.components(dict(xy=xy,camera=np.asarray(features),scores=p,label=label),4)


def test_translating_shape_two_lags_and_static_backup():
    now = item([(10,10),(10,11),(11,10)],[np.eye(3)[0]]*3)
    old = item([(9,10),(9,11),(10,10)],[np.eye(3)[0]]*3)
    older = item([(8,10),(8,11),(9,10)],[np.eye(3)[0]]*3)
    shift = shape.resolve(now,[(old,np.eye(3),.5),(older,np.eye(3),1.)])
    assert np.allclose(shift['whole'],[[.8,0.]])
    assert np.allclose(shift['one'],shift['whole'])
    wrong = shape.resolve(now,[(old,np.eye(3),.5),(now,np.eye(3),1.)])
    assert np.array_equal(wrong['whole'],[[0.,0.]])
    pose = np.eye(3)
    pose[0,2]=.4
    assert np.allclose(shape.resolve(now,[(old,pose,.5),(older,pose@pose,1.)])['whole'],0.)


def test_no_sources_and_never_duplicate_a_match():
    current = item([(20,10),(30,10)],[np.eye(3)[0]]*2)
    past = item([(19,10)],[np.eye(3)[0]])
    missing = item([],[])
    assert current.count==2
    assert missing.count==0
    result = shape.resolve(current,[(past,np.eye(3),.5),(missing,np.eye(3),1.)])
    assert np.allclose(result['one'],[[.8,0.],[0.,0.]])
    assert np.allclose(result['whole'],0.)


def test_motion_grid_transport_uses_fixed_height_and_clips_outside():
    q = np.array([[0,2,3],[5,2,3],[6,3,3],[6,3,4]])
    v = np.array([[-.8,0.],[.8,.8],[0.,0.],[0.,0.]])
    dst = shape.destinations(q,v,.5)
    assert dst.tolist()==[-1,(6*200+3)*16+3,(6*200+3)*16+3,(6*200+3)*16+4]


def test_missing_locations_do_not_wrap_to_last_grid_cells():
    from tools.eval import audit_v174 as audit
    xyz = np.array([[199,199,z] for z in range(16)])
    speed = np.zeros((16,len(audit.MODES),2))
    support = audit.masks(xyz,speed,.5)
    table = np.array([[-1],[39999]],np.int32)
    indices = audit.sample(np.arange(32),table)
    assert (indices[:16]==-1).all()
    assert not support[indices[:16]].any()
    assert support[indices[16:]].all()


def test_association_rotation_swapped_xy():
    q = np.array([[95,100],[95,101],[95,102]])
    old = item(q,[[1.,0.]]*3)
    here = item(np.column_stack([199-q[:,1],q[:,0]]),[[1.,0.]]*3)
    pose = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    est = shape.resolve(here,[(old,pose,.5),(old,pose,1.)])
    assert np.allclose(est['whole'],0.)
    assert np.allclose(est['no_camera'],0.)


def test_point_reference_and_all_direction_controls_share_support():
    from tools.eval import audit_v174 as audit
    xy = np.array([[3,2],[4,2]])
    weights = np.ones((2,16,2),np.float32)
    labels = np.full((2,16),17)
    labels[0,0]=4
    labels[1,:2]=4
    v = np.array([[3.,1.],[1.,1.]])
    frame = dict(xy=xy,scores=weights,label=labels,velocity=v,camera=np.eye(2))
    group = shape.components(frame,4)
    q = shape.resolve(group,[(group,np.eye(3),.5),(group,np.eye(3),1.)])
    xyz,vel = audit.estimates(group,frame,q)
    assert len(xyz)==3
    assert np.array_equal(vel[:,1],v[[0,1,1]])
    assert np.allclose(vel[:,2],[2.,1.])
    n = len(audit.DIRECT)
    assert np.array_equal(vel[:,1:1+n],-vel[:,1+n:])
