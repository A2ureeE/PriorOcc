import pytest
import torch
from tools.eval import choice_v312 as choice, decode_v312 as fast, forecast_paths as fp
from tools.eval.arrival_v293 import Update


def test_log_iou_is_the_original_loss_and_gradient():
    torch.manual_seed(13)
    p = torch.randn(5,41,18,dtype=torch.float64).softmax(-1).requires_grad_()
    y = torch.randint(2,18,p.shape[:2])
    y[2,:] = 17
    ref = torch.stack([fp.tr.objective(a,b) for a,b in zip(p,y)]).mean()
    x = choice.objective(p,y)
    torch.testing.assert_close(ref,x)
    torch.testing.assert_close(torch.autograd.grad(ref,p)[0],torch.autograd.grad(x,p)[0])


def test_one_score_per_class_permutation_except_free():
    torch.manual_seed(18)
    v = torch.randn(5,128,4,18).softmax(-1)
    q = torch.randn(5,128,2,17).softmax(-1).sqrt()
    s = choice.Choice('semantic')
    assert sum(p.numel() for p in s.parameters())==126
    torch.testing.assert_close(s(v,q),choice.Choice('plain')(v,None))
    with torch.no_grad():
        s.weight.normal_()
    perm = torch.cat((torch.randperm(17),torch.tensor([17])))
    torch.testing.assert_close(s(v[...,perm],q[...,perm[:-1]]),s(v,q)[...,perm])
    assert (s(v,q)-s(v,q[...,perm[:-1]])).abs().max()>.001
    loss = choice.objective(s(v,q),torch.randint(0,18,(5,128)))
    loss.backward()
    assert torch.isfinite(s.weight.grad).all() and s.weight.grad[...,6:9].abs().sum()>0.


def test_images_cannot_change_uninformed_controls():
    p = torch.randn(5,21,4,18).softmax(-1)
    q = torch.rand(5,21,2,17)
    for arm in ('coverage','blind','plain'):
        s = choice.Choice(arm)
        with torch.no_grad():
            s.weight.normal_()
        z = q.roll(4,-1) if arm=='coverage' else torch.zeros_like(q)
        torch.testing.assert_close(s(p,q),s(p,z))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA readout')
def test_cold_recent_and_transported_readouts():
    torch.manual_seed(312)
    a,b = torch.randn(2,200,200,16,18,device='cuda').softmax(-1).half()
    h = torch.randn(80000,20,device='cuda').softmax(-1).sqrt().half()
    maps = torch.randint(-1,40000,(5,3,40000),device='cuda',dtype=torch.int32)
    maps[0,0] = torch.arange(40000,device='cuda')
    maps[:,1,::10] = -1
    maps[1:,0,::9] = -1
    def changes(n):
        loc = torch.randint(-3,5,(n,40000),device='cuda',dtype=torch.int32).clamp_min(-1)
        return Update(torch.randn(5,16,18,device='cuda').softmax(-1).half(),loc)
    for arm in ('semantic','coverage','plain','blind'):
        module = choice.Choice(arm).cuda().eval().requires_grad_(False)
        module.routes.normal_()
        module.bias.normal_()
        if arm!='plain':
            module.weight[:,:,:6].normal_()
            if arm=='semantic':
                module.weight[:,:,6:].normal_()
            elif arm=='coverage':
                module.weight[:,:,9:].normal_()
        param = fast.prepare(module)
        for cold,i,j in [(True,None,None),(False,None,None),(False,changes(4),changes(5))]:
            labels = fast.predict(a,b,maps,i,j,h,param,cold)
            assert labels.dtype==torch.uint8 and labels.shape==(5,200,200,16)
            fast.verify(labels,a,b,maps,i,j,h,module,cold)
