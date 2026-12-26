"""Check sparse/dense class residuals and the diagnostic's local derivatives."""
import pytest
import torch

from tools.eval.audit_column_residual import b,cs,terms,fit


def test_score_curvature_against_independent_hessian():
    torch.manual_seed(37)
    q = torch.rand(20,3,17,dtype=torch.float64)
    logits = torch.randn(20,17,dtype=torch.float64)
    labels = torch.randint(0,17,(20,))
    def obj(w):
        z = logits+torch.einsum('r,nrc->nc',w,q)
        return -torch.nn.functional.cross_entropy(z,labels,reduction='sum')
    g,h = terms(q,logits.softmax(1),labels)
    zero = torch.zeros(3,dtype=torch.float64)
    torch.testing.assert_close(g,torch.autograd.functional.jacobian(obj,zero))
    torch.testing.assert_close(h,-torch.autograd.functional.hessian(obj,zero))
    for mode in ('shallow','layers'):
        result = fit(torch.zeros(16,3).double(),torch.zeros(16,3,3).double(),mode)
        assert result.shape==(16,3) and not result.any()


@pytest.mark.parametrize('mode',cs.MODES)
def test_voxel_addition_and_selected_columns(mode):
    module = cs.ColumnSemanticReadout(mode)
    c = torch.rand(3,71,4,5,requires_grad=True)
    z = torch.randn(3,4,5,16,17)
    torch.testing.assert_close(module(z,c),z,rtol=0.,atol=0.)
    with torch.no_grad():
        module.height.normal_()
    q = torch.log1p(c[:,20:].permute(0,2,3,1).reshape(3,4,5,3,17)*17.)
    if mode=='pooled':
        q = q.mean(-2,keepdim=True).expand_as(q)
    if mode=='wrong':
        q = q.roll(5,-1)
    weight = module.height
    if mode=='shallow':
        weight = weight.mean(0,keepdim=True).expand_as(weight)
    reference = z+torch.einsum('zr,nyxrc->nyxzc',weight,q)
    actual = module(z,c)
    torch.testing.assert_close(reference,actual)
    sites = torch.tensor([7,23,41,58,2])
    scores = z.reshape(-1,16,17).index_select(0,sites)
    torch.testing.assert_close(reference.reshape(-1,16,17)[sites],module(scores,c,sites))
    actual.square().mean().backward()
    assert not c.grad[:,:20].any() and c.grad[:,20:].abs().sum()>0
    assert module.height.grad.abs().sum()>0
    torch.testing.assert_close(module(z,torch.zeros_like(c)),z)
    with pytest.raises(ValueError):
        module(scores,c)


@pytest.mark.parametrize('mode',cs.MODES)
def test_head_preserves_rgb_teacher_baseline_at_initialization_and_3d_map(monkeypatch,mode):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    x = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*3.
    args = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    torch.manual_seed(97)
    ref = b.RealV7BenchModel('Real_v109_both',*args).eval()
    torch.manual_seed(97)
    net = b.RealV7BenchModel('Real_v125_'+mode,*args).eval()
    assert net.variant in b.CITY_TRAIN and not net.requires_prior
    assert sum(p.numel() for p in net.parameters())==150111+48
    with torch.no_grad():
        forward = lambda:net.forward_frame(x,None,xyz,batch_size=2)[0]
        original = ref.forward_frame(x,None,xyz,batch_size=2)[0]
        torch.testing.assert_close(forward(),original,rtol=0.,atol=0.)
        net.net.column.height.normal_()
        net.net.head_free.bias.fill_(-10.)
        all_logits = forward()
        labels = net.forward_frame(x,None,xyz,batch_size=2,labels_only=True)[0]
        assert torch.equal(labels,all_logits.argmax(-1))
    net.train()
    pred,_,aux,_ = net.forward_frame(x,None,xyz,return_aux=True,batch_size=2)
    pred.square().mean().backward()
    assert net.net.column.height.grad.abs().sum()>0
    assert net.lifter.s_vis.weight.grad.abs().sum()>0
