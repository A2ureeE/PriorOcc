import torch
from tools.eval import targets_v221 as t


def test_bounds_and_unseen():
    xyz = torch.tensor([[-40.,-40.,-1.],[-40.01,0.,0.],[39.99,39.99,5.39],[.4,0.,5.41],
                        [1.,1.,1.],[-.11,-.11,-.11],[0.,0.,-1.02],[2.,2.,2.]])
    xyz = xyz[None,:,None,None,:].expand(6,-1,-1,-1,-1)
    mask = torch.ones(200,200,16,dtype=torch.bool)
    y = torch.zeros_like(mask,dtype=torch.uint8)
    mask[102,102,5] = False
    y[0,0,0] = 9
    y[-1,-1,-1] = 13
    y[99,99,2] = 11
    y[105,105,7] = 17
    target,support = t.targets(xyz,y,mask)
    assert target.tolist()==[[9,255,13,255,255,11,255,255]]*6
    assert support.tolist()==[[True,False,True,False,True,True,False,True]]*6


def test_no_label_no_loss():
    y = torch.tensor([[255,255],[4,255],[12,9],[1,0]],dtype=torch.uint8)
    p = torch.tensor([[.3,.7],[.7,.3],[.2,.8],[.5,.5]])
    q,w = t.marginals(y,p)
    torch.testing.assert_close(q.sum(1),torch.tensor([0.,1.,1.,1.]))
    torch.testing.assert_close(q[2,9],torch.tensor(2./3))
    torch.testing.assert_close(w[2],torch.tensor([1./3,2./3]))
    assert (w[y==255]==0).all()
    assert t.movable(y).tolist()==[[False,False],[True,False],[False,True],[False,False]]
    rec = t.statistics(y,p,y<255)
    assert rec['visible']==3 and rec['mobile_static']==1 and rec['car_ground']==0
