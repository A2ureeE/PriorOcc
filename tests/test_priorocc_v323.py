import numpy as np
import torch
from tools.eval import subcell_v323 as solver


def test_subcell_limits_and_axis_order():
    ids = torch.tensor([0,15,16,3200,639999])
    torch.testing.assert_close(solver.center(ids),torch.tensor([
        [-39.8,-39.8,-.8],[-39.8,-39.8,5.2],[-39.8,-39.4,-.8],[-39.4,-39.8,-.8],[39.8,39.8,5.2]]))
    torch.testing.assert_close(solver.center(ids,2)[[0,-1]],
                               torch.tensor([[-39.6,-39.6,-.6],[39.6,39.6,5.]]))


def test_geometry_and_category_have_different_centers():
    ids = torch.tensor([1,2,16,32])
    local = torch.tensor([[-.2,.1,0.],[.2,-.1,0.],[.1,0.,.2],[.2,.2,0.]])
    mass = torch.tensor([.4,.4,.1,.1])
    votes = torch.zeros(4,17)
    votes[:,0] = mass
    votes[1,0],votes[1,7] = 0.,.4
    values = {k:votes for k in solver.EVIDENCE[1:]}
    rays = solver.Rays(ids,solver.center(ids)+local,local,mass,values)
    labels = torch.tensor([7,7,-1,3])
    change = solver.offset(rays,labels)
    torch.testing.assert_close(change[0,0],torch.tensor([0.,0.]))
    torch.testing.assert_close(change[0,1],torch.tensor([.2,-.1]))
    assert not change[1,1:].any() and not change[2:].any()


def test_offset_pairing_uses_past_rotation_and_matched_actors_only():
    rotation = np.array([[0.,-1.],[1.,0.]])
    p = np.array([[[.2,.0]],[[.1,.1]]])
    cur = np.array([[[.2,-.1]],[[.1,.05]]])
    vel = p/2
    a,b = solver.align(cur,p,vel,np.array([-1,0]),rotation,.5)
    np.testing.assert_allclose(a,[[[0.,0.]],[[.2,-.3]]])
    np.testing.assert_allclose(b,[[[0.,0.]],[[.1,-.1]]])
