import numpy as np
import torch
from tools.eval import changes_v227 as c


def test_previous_ego_cell_lookup():
    i = torch.tensor([0,3200,3200*100+57,3200*199])
    j,use = c.align(np.eye(4),i)
    assert use.all()
    torch.testing.assert_close(i,j)
    m = np.eye(4)
    m[0,3] = .4
    j,use = c.align(m,i)
    assert use.tolist()==[False,True,True,True]
    torch.testing.assert_close(i[1:]-3200,j[1:])


def test_spatial_roles_preserve_each_column_mass_and_symmetry():
    g = torch.Generator().manual_seed(611)
    p = torch.rand((8,5),generator=g)
    z = torch.randn((8,17),generator=g)
    a = torch.rand((8,5),generator=g)
    xyz = torch.rand((2,5,2,2,3),generator=g)
    out = c.scatter(xyz,p,a,z)
    torch.testing.assert_close(out[:,0].sum(),p.sum())
    assert out.min()>=-1.e-6 and (out[:,1:]<=out[:,0:1]+1.e-6).all()
    torch.testing.assert_close(out[:,4]+out[:,5],2*out[:,1])
    assert (out[:,1]-out[:,2]).abs().max()>1.e-4


def test_sign_and_common_support():
    y = torch.tensor([4,17,11,4,4,11,11,17],dtype=torch.uint8)
    x = torch.tensor([17,4,4,11,4,11,17,4],dtype=torch.uint8)
    mask = torch.ones(len(y),dtype=torch.bool)
    last,now = [torch.cat((torch.ones(len(t),1),(t==4).float()[:,None].expand(-1,5)),1) for t in (x,y)]
    last[-1,0] = 0
    lines = dict(c.compare(last,now,x,y,mask,mask,np.eye(4)))
    assert lines['depart'][0].tolist()==[3,2,2,2,2,0]
    assert lines['appear'][0].tolist()==[2,2,2,2,2,0]
    assert lines['stay_car'][0].tolist()==[1,1,.5,0,0,0]
    assert lines['show_surface'][0].tolist()==[1,1,1,1,1,0]
