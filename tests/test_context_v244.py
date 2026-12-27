import torch
from tools.eval.compare_v244 import context


def test_soft_ground_cannot_remove_physical_support():
    p = torch.full((6,88,1,3),1/88.)
    xyz = torch.zeros(*p.shape,3)
    xyz[:,0,:,:,2] = -1.
    xyz[:,1:20,:,:,2] = -2.
    floor = torch.tensor([1.,0.,.5]).expand(6,1,3)
    sites,w = context(p,xyz,floor,'soft')
    assert len(sites.depth)==p.numel()
    assert (w[:,0]==1).all() and (w[:,20:]==1).all()
    torch.testing.assert_close(w[:,1:20],(1.-floor[:,None]).expand(-1,19,-1,-1))
    low,_ = context(p,xyz,floor,'other')
    mask = torch.zeros_like(p.flatten(),dtype=torch.bool).scatter_(0,low.depth,True).view_as(p)
    assert mask[:,0].all() and mask[:,1:20,:,[0,2]].sum()==0 and mask[...,1].all()
