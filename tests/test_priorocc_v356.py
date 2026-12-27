import torch
from torch.nn import functional as F
from projects.priorocc31 import ownership as law


def test_preserve_each_group_and_background():
    rng = torch.Generator().manual_seed(350)
    role = F.one_hot(torch.arange(17)%3,3).float()
    gains = torch.tensor([1.,-1.,2.])
    x = torch.randn(97,18,generator=rng).softmax(1)
    x[0] = F.one_hot(torch.tensor(17),18)
    q = torch.rand(97,17,generator=rng)
    q[1].zero_()
    actual = law.concentrated(x,q,gains,role)
    torch.testing.assert_close(actual[:,:17]@role,x[:,:17]@role)
    torch.testing.assert_close(actual[:,17],x[:,17])
    torch.testing.assert_close(actual[:,1:17:3],x[:,1:17:3])
    torch.testing.assert_close(actual[1],x[1])
    restored = law.concentrated(actual,q,gains,role,True)
    torch.testing.assert_close(restored,x)


def test_group_conflict_is_local():
    role = F.one_hot(torch.arange(17)%3,3).float()
    gain = torch.tensor([1.,0.,-1.])
    x = torch.zeros(3,18)
    x[0,3] = 10.
    x[1,0] = 10.
    q = torch.zeros(3,17)
    q[:2,0] = 1.
    shift = (q.square()@role).sqrt()@role.T
    exact,reliable = law.alternatives(x,shift,q,gain,role)
    assert exact[0,0]/exact[0,3]>reliable[0,0]/reliable[0,3]
    assert reliable[0,17]>exact[0,17]
    torch.testing.assert_close(exact[2],x[2].softmax(0))
    torch.testing.assert_close(reliable[2],x[2].softmax(0))
