import numpy as np

from tools.eval import audit_path_motion as motion


def test_oriented_box_has_local_length_on_x_and_width_on_y():
    box = dict(translation=[5.,0.,1.],size=[2.,6.,2.],rotation=[2**-.5,0.,0.,2**-.5])
    pts = np.array([[5.,2.5,1.],[6.3,0.,1.],[5.,0.,2.5]])
    assert motion.inside(pts,box).tolist()==[True,False,False]


def test_ego_translation_and_visible_departure():
    ego = np.eye(4)
    ego[0,3] = .8
    gt = np.full((200,200,16),17,dtype=np.uint8)
    visible = np.ones_like(gt,dtype=bool)
    idx = np.array([[102,98,3],[103,98,3],[105,98,3],[0,1,1]])
    world = motion.world_centres(idx,np.eye(4))
    np.testing.assert_array_equal(motion.grid_index(world,ego),idx-[2,0,0])
    visible[101,98,3]=False
    gt[103,98,3]=4
    at = motion.vacated(world,ego,gt,visible)
    assert len(at)==1
    assert np.unravel_index(at[0],gt.shape)==(100,98,3)


def test_entrants_require_a_linked_track_and_changed_support():
    box = dict(translation=[0.,0.,0.],size=[2.,2.,2.],rotation=[1.,0.,0.,0.])
    xyz = np.array([[0.,0.,0.],[1.2,0.,0.]])
    assert motion.entered(xyz,box).tolist()==[False,True]
    assert not motion.entered(xyz,None).any()
