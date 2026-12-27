"""Conservation, complete donor gradients and range-conditioned channels."""
import numpy as np
import torch
from tools.eval import channel_v299 as c, terminal_v299 as t
from collections import namedtuple


def test_no_direction_means_no_reassignment():
    torch.manual_seed(911)
    p = torch.rand(23,88)
    p = p/p.sum(1,keepdim=True)
    p[0] = 0.
    p[1] = 0.
    p[1,4] = .5
    a = c.balance(p,torch.rand(len(p),1))
    torch.testing.assert_close(a.sum(1),torch.zeros(len(p)),atol=1.e-6,rtol=0.)
    assert a.abs().max()>0. and not a[:2].count_nonzero()
    i,d = torch.where(p>0.)
    q = torch.randn(len(p),17).softmax(-1)
    delta = c.summarize(i,a[i,d],q[i],len(p))
    assert delta.abs().max()<1.e-6
    torch.testing.assert_close(c.summarize(i,p[i,d],q[i],len(p))[1:],q[1:])
    x = torch.randn(len(p),64)
    w = torch.randn(17,64)*10.
    h = torch.randn(len(p),17)
    v = c.vector(x,h,w)
    assert (v.abs()<=x.abs()).all()
    y = p[:,:,None]*x[:,None]+a[:,:,None]*v[:,None]
    torch.testing.assert_close(y.sum(1),p.sum(1)[:,None]*x,atol=2.e-6,rtol=1.e-6)
    assert (y*x[:,None]).min()>-1.e-6


def test_channel_sign_and_class_permutation():
    torch.manual_seed(92)
    q = torch.rand(4,17).softmax(-1)
    ray = torch.tensor([0,0,1,1])
    a = torch.tensor([-.25,.25,-.125,.125])
    v = c.summarize(ray,a,q,2)
    torch.testing.assert_close(v,.5*(q[1::2]-q[::2]))
    x,w = torch.randn(2,64),torch.randn(17,64)
    order = torch.randperm(17)
    y = c.vector(x,v,w)
    torch.testing.assert_close(y,c.vector(x,v[:,order],w[order]))
    torch.testing.assert_close(y,-c.vector(x,-v,w))


def test_padded_origins_match_real_paths_and_gradients():
    Track = namedtuple('Track','site observed velocity weight')
    rng = np.random.default_rng(111)
    torch.manual_seed(80)
    plans = []
    for k,n in enumerate([4,2]):
        model = Track(np.arange(n)+2,rng.standard_normal((n,2))*.2*k,
                      rng.standard_normal((n,2)),rng.random(n))
        plans.append(t.samples.transfer.prepare(model,'split',bool(k),shape=(4,4)))
    vols = [torch.rand(4,4,16,18,requires_grad=True) for _ in range(2)]
    maps = rng.integers(-1,16,(5,3,16))
    draw = rng.integers(0,5,2000),rng.integers(0,256,2000),rng.integers(0,18,2000)
    sel = t.gather(draw,maps,plans)
    packed = t.compile_window(sel,plans)
    unique = torch.stack([f.view(-1,18)[i] for f,i in zip(vols,packed.positions)])
    batch = t.select(unique,packed)
    reference = t.samples.compile_batch(sel,plans,[np.ones((n,4)) for n in (4,2)],vols)
    a,b = [t.law.move(p,p.r) for p in (batch,reference)]
    torch.testing.assert_close(a,b)
    random = torch.randn_like(a)
    da = torch.autograd.grad((a*random).sum(),vols)
    db = torch.autograd.grad((b*random).sum(),vols)
    for x,y in zip(da,db):
        torch.testing.assert_close(x,y,rtol=1.e-4,atol=5.e-6)
        assert x.norm()>0


def test_empty_foreground_and_threshold():
    joint = torch.full((4,18),.05)
    joint[:,17] = .15
    semantic = torch.rand(4,17)
    price = torch.ones(18)
    price[-1] = 0.
    mask,cls = t.train_loss(semantic,joint,torch.full((4,),17),price)
    assert cls==0. and abs(float(mask)+np.log(.75))<1.e-6
