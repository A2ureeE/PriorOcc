import torch
import pytest

from tools.eval.parallax_v168 import evidence, previous_points, project, voxel_score, pair_quality, candidates


def test_previous_rigid_inverse():
    p = torch.tensor([[0.,-2.,1.],[3.,1.,4.]])
    transform = torch.tensor([[0.,-1.,0.,2.],[1.,0.,0.,1.],[0.,0.,1.,-.5],[0.,0.,0.,1.]])
    torch.testing.assert_close(previous_points(p @ transform[:3,:3].T+transform[:3,3],transform),p)
    with pytest.raises(ValueError):
        previous_points(p,torch.eye(3))


def test_frustum_roundtrip_and_invalid():
    from tools.eval.eval_real_nuscenes_v7 import make_frustum_ego
    pose = torch.eye(4).repeat(2,1,1)
    pose[1,:3,3] = torch.tensor([5.,.1,1.])
    pose[1,:2,:2] = torch.tensor([[0.,-1.],[1.,0.]])
    intrinsics = torch.tensor([[530.,0.,340.],[0.,520.,156.],[0.,0.,1.]]).repeat(2,1,1)
    grid = make_frustum_ego(pose,intrinsics,'cpu')
    idx = torch.tensor([[1,47,6,8],[1,87,15,43],[0,0,0,0]])
    c,d,y,x = idx.T
    vox = grid[c,d,y,x]
    pixel,depth,valid = project(vox,c,pose,intrinsics)
    assert valid.all() and torch.equal(depth,d)
    torch.testing.assert_close(pixel,c*704+y*44+x)
    invalid = torch.tensor([[0.,0.,-1.],[50.,0.,10.],[0.,0.,46.]])
    assert not project(invalid,torch.zeros(3,dtype=torch.long),pose,intrinsics)[2].any()


def test_cropped_voxel_lookup_and_score():
    volume = torch.zeros(2,3,4,18)
    volume[1,2,0,7] = .9
    volume[1,2,0,17] = .1
    data = torch.tensor([[-39.4,-39.,-.8],[-41.,-39.,-.8],[-39.4,-39.,2.]])
    q = voxel_score(volume,data)
    assert q.shape==(3,17) and q[0,7]==.9 and q[1:].sum()==0
    assert torch.equal(evidence(q[1:]),q[1:])


def test_cross_ratio_and_substitution():
    scores = torch.zeros(4,17)
    labels = torch.tensor([4,3,7,9])
    scores[0,4],scores[2,7],scores[3,3] = 2.,2.,3.
    m = pair_quality(scores,labels)
    assert m[:,0].tolist()==[1.,0.]
    scores += torch.arange(17)[None,:].float()
    scores += torch.arange(4)[:,None].float()
    torch.testing.assert_close(m[:,:2],pair_quality(scores,labels)[:,:2])
    assert pair_quality(torch.zeros_like(scores),labels)[:,0].tolist()==[.5,.5]
    with pytest.raises(ValueError):
        pair_quality(scores,labels[:3])


def test_live_requires_both_endpoints_in_bounds():
    from types import SimpleNamespace
    frame = SimpleNamespace(hw=44,dp=torch.full((44,88),1./88))
    frame.dp[:2,2:4] = .5
    points = torch.zeros(1,88,1,44,3)
    points[0,2,0,1,2] = 5.4
    rows = torch.tensor([[0,2,3,4,7],[1,2,3,4,7],[2,2,3,4,7]])
    assert candidates(frame,points,rows)[-1].tolist()==[True,False,False]
